#pragma once
#include "async_depth.h"
#include "qnn_depth.h"
#ifndef PILI_DA2_VARIANT
#include <net.h>
#include <gpu.h>
#include <cpu.h>
#include <pipelinecache.h>
#endif
#include <unistd.h>

namespace pilivr {

struct DepthPacket : DepthFrame {
    double executeMs=-1.,callMs=-1.;
    pilivr_qnn::HtpSample sample{};
    bool sharedIo=false;
};

// Created, used and destroyed exclusively by the inference thread. QNN's
// recurrent buffers, borrowed outputs and power vote never cross threads.
struct DepthModel {
    int w,h;
#ifndef PILI_DA2_VARIANT
    ncnn::Net net;
#endif
    std::unique_ptr<pilivr_qnn::QnnDepth> qnn;
    bool usingQnn=false;

    DepthModel(AAssetManager* assets,int w,int h,void* cache):w(w),h(h){
#ifdef PILI_DA2_VARIANT
        require((w==448 && h==252) || (w==518 && h==294), "Unsupported Stage A resolution");
        const std::string assetStem="da2_"+std::to_string(w)+"_" PILI_DA2_VARIANT;
        std::string graph=assetStem;
#ifdef PILI_DA2_R1
        if(w==518)graph=pilivr_r1::graphName;
#endif
        qnn=std::make_unique<pilivr_qnn::QnnDepth>(
            assets,w,h,"qnn/"+assetStem+"_htp_v69.bin",graph,false,true);
        require(qnn->ok(),"Invalid DA2 context "+graph);
        usingQnn=true;
#else
        require((w==320 && h==192) || (w==384 && h==224) || (w==512 && h==288),
                "Unsupported ZipDepth resolution");
        if(w==384 || w==512){
            const std::string qAsset="qnn/zip"+std::to_string(w)+"_w8a16_v2_htp_v69.bin";
            const std::string qGraph="zip"+std::to_string(w)+"_w8a16_v2";
            auto cand=std::make_unique<pilivr_qnn::QnnDepth>(assets,w,h,qAsset,qGraph,false);
            if(cand->ok()){
                qnn=std::move(cand);
                usingQnn=true;
            }
        }
#endif
#ifndef PILI_DA2_VARIANT
        if(!usingQnn){
            net.set_vulkan_device(0);
            net.opt.pipeline_cache=static_cast<ncnn::PipelineCache*>(cache);
            net.opt.num_threads=2;
            net.opt.openmp_blocktime=0;
            net.opt.use_vulkan_compute=true;
            net.opt.use_fp16_packed=true;
            net.opt.use_fp16_storage=true;
            net.opt.use_fp16_arithmetic=true;
            std::string p="zip_"+std::to_string(w)+".param";
            require(net.load_param(assets,p.c_str())==0,"load "+p);
            require(net.load_model(assets,"zip.bin")==0 && net.opt.use_vulkan_compute,"ZipDepth weights / Vulkan");
        }
#else
        (void)cache;
#endif
    }
    ~DepthModel(){ if(qnn) qnn->setPowerMode(false); }

    void execute(DepthPacket& job,bool reset){
        const auto& rgba=job.rgba;
        DepthCadenceInput frame{};
        frame.ptsNs=job.pts;
        frame.pausedOrPreview=job.paused;
        frame.sceneCut=reset;
        const float* raw=nullptr;
#ifndef PILI_DA2_VARIANT
        ncnn::Mat output;
#endif
        if(usingQnn){
            if(reset) qnn->resetState();
            raw=qnn->infer(rgba.data(),job.inspect,frame);
            job.callMs=qnn->callMs();
            job.executeMs=qnn->executeMs();
            job.sample=qnn->htpSample();
            job.sharedIo=qnn->sharedIo();
        }
#ifndef PILI_DA2_VARIANT
        else {
            auto input=ncnn::Mat::from_pixels(rgba.data(),ncnn::Mat::PIXEL_RGBA2RGB,w,h);
            const float units[]={1.f/255,1.f/255,1.f/255};
            input.substract_mean_normalize(nullptr,units);
            auto ex=net.create_extractor();
            require(!ex.input("in0",input)&&!ex.extract("out0",output),"ZipDepth inference failed");
            require(output.w==w&&output.h==h&&output.c==1&&output.elemsize==4&&output.elempack==1,"bad ZipDepth size");
            raw=static_cast<const float*>(output.data);
        }
#endif
        if(!raw) return;
        job.raw.assign(raw,raw+size_t(w)*h);
        job.ok=std::all_of(job.raw.begin(),job.raw.end(),[](float x){return std::isfinite(x);});
    }
};

class DepthBackend {
    AAssetManager* assets;
    const std::string& cachePath;
    const std::atomic<int>* playbackMode;
#ifndef PILI_DA2_VARIANT
    std::unique_ptr<ncnn::PipelineCache> pipelines;
#endif
    std::unique_ptr<DepthModel> model;
    uint64_t generation=0,lastShot=0;
    bool high=false;
    bool sustained=false,needBurst=false;
    int onTime=0;
    std::chrono::steady_clock::time_point retry{};
    void loadModel(int width,int height){
        model.reset(); // one resident context, including during tier switches
        sustained=needBurst=false;onTime=0;
        generation=0;
        void* cache=nullptr;
#ifndef PILI_DA2_VARIANT
        if(!pipelines){
            require(ncnn::get_gpu_count()>0,"Vulkan GPU unavailable");
            ncnn::set_omp_num_threads(2);
            ncnn::set_kmp_blocktime(0);
            LOGI("Vulkan %s",ncnn::get_gpu_info(0).device_name());
            pipelines=std::make_unique<ncnn::PipelineCache>(ncnn::get_gpu_device(0));
            if(access(cachePath.c_str(),R_OK)==0) pipelines->load_cache(cachePath.c_str());
        }
        cache=pipelines.get();
#else
        (void)cachePath;
#endif
        model=std::make_unique<DepthModel>(assets,width,height,cache);
#ifndef PILI_DA2_VARIANT
        const auto temp=cachePath+".new";
        if(pipelines->save_cache(temp.c_str())==0) rename(temp.c_str(),cachePath.c_str());
#endif
        if(model->qnn)model->qnn->setPowerMode(high,sustained);
        LOGI("DEPTH async model ready %dx%d QNN=%d",width,height,int(model->usingQnn));
    }
    void preload(int launchDepth){
#ifdef PILI_DA2_VARIANT
        if(launchDepth==518||launchDepth==448){
            try {loadModel(launchDepth,launchDepth==518?294:252);}
            catch(const std::exception& ex){
                model.reset();
                LOGI("DEPTH preload unavailable, retry on first frame: %s",ex.what());
            }
        }
#else
        (void)launchDepth;
#endif
    }
public:
    DepthBackend(AAssetManager* assets,const std::string& path,int launchDepth=0,
                 const std::atomic<int>* selectedMode=nullptr)
        :assets(assets),cachePath(path),playbackMode(selectedMode){
        preload(launchDepth);
    }
    void power(bool value){
        // A 3D video selected in the library can spend hundreds of ms opening
        // its decoder. Use the first playback power vote to prepare the model
        // on this worker. Browsing alone allocates no model or recurrent state.
        const bool opening=value && !high && !model && playbackMode;
        high=value;
        if(opening && std::chrono::steady_clock::now()>=retry){
            preload(playbackMode->load());
            return;
        }
        if(!high){sustained=false;onTime=0;}
        if(model && model->qnn) model->qnn->setPowerMode(high,sustained);
    }
    void process(DepthPacket& job) noexcept {
        job.ok=false;
        job.executeMs=job.callMs=-1.;
        try {
            if(!model || model->w!=job.w || model->h!=job.h){
                if(std::chrono::steady_clock::now()<retry) return;
                loadModel(job.w,job.h);
            }
            // Only lower this context's QNN vote after the enhanced model has
            // demonstrated headroom. Leave a guard before the 33.3 ms deadline.
            const bool eligible=high&&model->qnn&&job.motion&&!job.inspect&&!job.paused&&job.w==518;
            if(!eligible){
                onTime=0;
                if(sustained){sustained=false;power(high);}
            }else if(!sustained&&!needBurst&&onTime>=12){
                sustained=model->qnn->setPowerMode(true,true);
                needBurst=!sustained;
            }
            model->execute(job,generation!=job.generation || lastShot!=job.shot);
            lastShot=job.shot;
            if(sustained&&(!job.ok||job.callMs>31.)){
                sustained=false;needBurst=true;power(high);
            }
            if(eligible&&!sustained&&!needBurst)
                onTime=job.ok&&job.callMs>=0.&&job.callMs<27.?onTime+1:0;
            generation=job.ok?job.generation:0;
            if(!job.ok) LOGE("DEPTH invalid inference result %dx%d",job.w,job.h);
        } catch(const std::exception& ex) {
            LOGE("DEPTH worker failure: %s",ex.what());
            model.reset();
            retry=std::chrono::steady_clock::now()+std::chrono::seconds(1);
        }
    }
};

} // namespace pilivr
