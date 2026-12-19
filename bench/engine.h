#pragma once
#include <android/NeuralNetworks.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "net.h"
#include "gpu.h"
#include "cpu.h"
#include "onnxruntime_cxx_api.h"
#include "nnapi_provider_factory.h"

using Clock = std::chrono::steady_clock;
inline double ms(Clock::time_point a, Clock::time_point b = Clock::now()) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
inline void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
struct Engine {
    std::string backend, model;
    int w, h;
    bool zip, da3;
    ncnn::Net net;
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "pilivr"};
    Ort::Session ort{nullptr};
    Ort::AllocatorWithDefaultOptions alloc;
    std::string input, output;
    std::vector<int64_t> shape;

    Engine(const std::string& backend, const std::string& model, int w, int h, int threads)
        : backend(backend), model(model), w(w), h(h), zip(model.find("zip") != std::string::npos),
          da3(model.find("da3") != std::string::npos) {
        require(w > 0 && h > 0 && w <= 2048 && h <= 2048 && threads >= 1 && threads <= 6, "bad model size or threads");
        ncnn::set_omp_num_threads(threads);
        ncnn::set_kmp_blocktime(0);
        if (backend == "ort" || backend == "nnapi" || backend == "xnn") {
            Ort::SessionOptions opt;
            opt.SetIntraOpNumThreads(backend == "xnn" ? 1 : threads);
            opt.AddConfigEntry("session.intra_op.allow_spinning", "0");
            if (backend == "nnapi") {
                uint32_t n = 0;
                ANeuralNetworks_getDeviceCount(&n);
                for (uint32_t i = 0; i < n; i++) {
                    ANeuralNetworksDevice* dev = nullptr;
                    const char* name = nullptr;
                    int32_t type = 0;
                    if (ANeuralNetworks_getDevice(i, &dev) == 0 && ANeuralNetworksDevice_getName(dev, &name) == 0) {
                        ANeuralNetworksDevice_getType(dev, &type);
                        fprintf(stderr, "NNAPI device=%s type=%d\n", name, type);
                    }
                }
                Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_Nnapi(opt,
                                  NNAPI_FLAG_CPU_DISABLED | NNAPI_FLAG_USE_FP16));
            }
            if (backend == "xnn") opt.AppendExecutionProvider("XNNPACK", {{"intra_op_num_threads", std::to_string(threads)}});
            ort = Ort::Session(env, (model + ".onnx").c_str(), opt);
            input = ort.GetInputNameAllocated(0, alloc).get();
            output = ort.GetOutputNameAllocated(0, alloc).get();
            shape = {1, 3, h, w};
            if (da3) shape.insert(shape.begin(), 1);
            fprintf(stderr, "ORT=%s input=%s output=%s\n", Ort::GetVersionString().c_str(), input.c_str(), output.c_str());
        } else {
            bool gpu = backend == "vk" || backend == "vk32" || backend == "vkmix";
            require(gpu || backend == "cpu" || backend == "cpu32", "unknown backend");
            if (gpu) {
                require(ncnn::get_gpu_count() > 0, "Vulkan unavailable");
                fprintf(stderr, "Vulkan=%s\n", ncnn::get_gpu_info(0).device_name());
                net.set_vulkan_device(0);
            }
            net.opt.num_threads = threads;
            net.opt.openmp_blocktime = 0;
            net.opt.use_vulkan_compute = gpu;
            bool half = backend != "vk32" && backend != "cpu32";
            net.opt.use_fp16_packed = net.opt.use_fp16_storage = half;
            net.opt.use_fp16_arithmetic = half && backend != "vkmix";
            require(net.load_param((model + ".ncnn.param").c_str()) == 0, "load_param failed");
            require(net.load_model((model + ".ncnn.bin").c_str()) == 0, "load_model failed");
            require(!gpu || net.opt.use_vulkan_compute, "Vulkan disabled by runtime");
            fprintf(stderr, "NCNN Vulkan=%d fp16storage=%d fp16arithmetic=%d\n",
                    net.opt.use_vulkan_compute, net.opt.use_fp16_storage, net.opt.use_fp16_arithmetic);
        }
    }
    ncnn::Mat prepare(const unsigned char* rgb, int sw, int sh) const {
        auto m = ncnn::Mat::from_pixels_resize(rgb, ncnn::Mat::PIXEL_RGB, sw, sh, w, h);
        const float mean[] = {255.f*.485f, 255.f*.456f, 255.f*.406f};
        const float stddev[] = {1.f/(255.f*.229f), 1.f/(255.f*.224f), 1.f/(255.f*.225f)};
        const float unit[] = {1.f/255, 1.f/255, 1.f/255};
        m.substract_mean_normalize(zip ? nullptr : mean, zip ? unit : stddev);
        return m;
    }
    void run(ncnn::Mat& m, float* depth) {
        const size_t count = size_t(w) * h;
        if (ort) {
            require(m.cstep == count, "ORT expects contiguous input");
            auto info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            auto x = Ort::Value::CreateTensor<float>(info, (float*)m.data, 3*count, shape.data(), shape.size());
            const char* iname = input.c_str();
            const char* oname = output.c_str();
            auto out = ort.Run(Ort::RunOptions{nullptr}, &iname, &x, 1, &oname, 1);
            require(out[0].GetTensorTypeAndShapeInfo().GetElementCount() == count, "unexpected ONNX output shape");
            std::copy_n(out[0].GetTensorData<float>(), count, depth);
        } else {
            auto ex = net.create_extractor();
            ncnn::Mat out;
            require(ex.input("in0",m) == 0 && ex.extract("out0",out) == 0, "ncnn inference failed");
            require(out.w == w && out.h == h && out.c == 1 && out.elemsize == 4 && out.elempack == 1,
                    "unexpected ncnn output shape");
            std::copy_n((float*)out.data, count, depth);
        }
    }
};
