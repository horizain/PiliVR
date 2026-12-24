#pragma once

#include <QnnInterface.h>
#include <QnnMem.h>
#include <climits>
#include <cstdint>
#include <dlfcn.h>

namespace pilivr_qnn {

// FastRPC exports these functions directly. Keep the vendor library optional.
struct RpcAllocator {
    void* (*alloc)(int, uint32_t, int) = nullptr;
    int (*fd)(void*) = nullptr;
    void (*release)(void*) = nullptr;
};

// One synchronous inference at a time. The caller must finish consuming the
// output before the next execute, and release all handles before contextFree.
class SharedIo {
public:
    SharedIo() = default;
    SharedIo(const SharedIo&) = delete;
    SharedIo& operator=(const SharedIo&) = delete;
    ~SharedIo() { reset(); }

    bool open(const QNN_INTERFACE_VER_TYPE& api, Qnn_ContextHandle_t ctx,
              const Qnn_Tensor_t& in, const Qnn_Tensor_t& out, size_t pixels,
              const Qnn_Tensor_t* stateIn = nullptr, const Qnn_Tensor_t* stateOut = nullptr,
              size_t stateElements = 0) {
        reset();
        lib_ = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) return false;
        RpcAllocator rpc;
        rpc.alloc = reinterpret_cast<decltype(rpc.alloc)>(dlsym(lib_, "rpcmem_alloc"));
        rpc.fd = reinterpret_cast<decltype(rpc.fd)>(dlsym(lib_, "rpcmem_to_fd"));
        rpc.release = reinterpret_cast<decltype(rpc.release)>(dlsym(lib_, "rpcmem_free"));
        return registerBuffers(api, ctx, in, out, pixels, rpc, stateIn, stateOut, stateElements);
    }

private:
    // The graph contract is checked by QnnDepth before allocation.
    bool registerBuffers(const QNN_INTERFACE_VER_TYPE& api, Qnn_ContextHandle_t ctx,
                      const Qnn_Tensor_t& in, const Qnn_Tensor_t& out, size_t pixels,
                      RpcAllocator rpc, const Qnn_Tensor_t* stateIn, const Qnn_Tensor_t* stateOut,
                      size_t stateElements) {
        if (!ctx || !api.memRegister || !api.memDeRegister ||
            bool(stateIn) != bool(stateOut) || bool(stateIn) != bool(stateElements) ||
            stateElements > INT_MAX / sizeof(float) ||
            !rpc.alloc || !rpc.fd || !rpc.release || !pixels || pixels > INT_MAX / sizeof(float)) {
            reset();
            return false;
        }
        rpc_ = rpc;
        Qnn_MemDescriptor_t desc[4] = {QNN_MEM_DESCRIPTOR_INIT, QNN_MEM_DESCRIPTOR_INIT,
                                       QNN_MEM_DESCRIPTOR_INIT, QNN_MEM_DESCRIPTOR_INIT};
        const Qnn_Tensor_t* tensors[] = {&in, &out, stateIn, stateOut};
        const uint32_t count = stateIn ? 4 : 2;
        for (uint32_t i = 0; i < count; ++i) {
            const auto& t = *tensors[i];
            auto& d = desc[i];
            if (t.version == QNN_TENSOR_VERSION_2) {
                d.memShape = {t.v2.rank, t.v2.dimensions, nullptr};
                d.dataType = t.v2.dataType;
            } else {
                d.memShape = {t.v1.rank, t.v1.dimensions, nullptr};
                d.dataType = t.v1.dataType;
            }
            // RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS (cached).
            const size_t bytes = i >= 2 ? stateElements * sizeof(float) : pixels * (i ? sizeof(float) : 3);
            buffers_[i] = rpc_.alloc(25, 1, int(bytes));
            d.memType = QNN_MEM_TYPE_ION;
            if (!buffers_[i] || (d.ionInfo.fd = rpc_.fd(buffers_[i])) < 0) {
                reset();
                return false;
            }
        }
        // QnnMem_register is atomic for a descriptor array.
        if (api.memRegister(ctx, desc, count, handles_) != QNN_SUCCESS) {
            reset();
            return false;
        }
        count_ = count;
        deregister_ = api.memDeRegister;
        return true;
    }

public:
    void reset() {
        if (deregister_) deregister_(handles_, count_);
        count_ = 0;
        deregister_ = nullptr;
        for (auto& p : buffers_) {
            if (p) rpc_.release(p);
            p = nullptr;
        }
        if (lib_) dlclose(lib_);
        lib_ = nullptr;
    }

    bool active() const { return deregister_ != nullptr; }
    uint8_t* input() const { return static_cast<uint8_t*>(buffers_[0]); }
    const float* output() const { return static_cast<const float*>(buffers_[1]); }
    float* stateInput() const { return static_cast<float*>(buffers_[2]); }
    const float* stateOutput() const { return static_cast<const float*>(buffers_[3]); }
    void bindState(Qnn_Tensor_t& in, Qnn_Tensor_t& out) const {
        bindOne(in, handles_[2]);
        bindOne(out, handles_[3]);
    }
    void bind(Qnn_Tensor_t& in, Qnn_Tensor_t& out) const {
        bindOne(in, handles_[0]);
        bindOne(out, handles_[1]);
    }

private:
    static void bindOne(Qnn_Tensor_t& t, Qnn_MemHandle_t handle) {
        if (t.version == QNN_TENSOR_VERSION_2) {
            t.v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
            t.v2.memHandle = handle;
        } else {
            t.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
            t.v1.memHandle = handle;
        }
    }

    void* lib_ = nullptr;
    RpcAllocator rpc_{};
    uint32_t count_ = 0;
    void* buffers_[4]{};
    Qnn_MemHandle_t handles_[4]{};
    QnnMem_DeRegisterFn_t deregister_ = nullptr;
};

} // namespace pilivr_qnn
