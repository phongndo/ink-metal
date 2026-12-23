// The little of Metal this engine needs: one device, runtime-compiled kernels, and the checkpoint mapped read-only.
#pragma once
#include <Metal/Metal.hpp>
#include <chrono>
#include <condition_variable>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

struct Tensor {
    std::string dtype;
    std::vector<uint32_t> shape;
    size_t offset = 0; // from the start of Checkpoint::buffer
    size_t bytes = 0;
};

class Gpu {
public:
    Gpu();
    ~Gpu();
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;
    MTL::Library* compile(const std::string& source);
    MTL::Library* library(const std::string& shader); // see assets.hpp
    MTL::ComputePipelineState* pipeline(MTL::Library* lib, const char* name,
                                        const MTL::FunctionConstantValues* constants = nullptr);
    MTL::Buffer* alloc(size_t bytes, bool shared = true);
    // Keeps all buffers from `alloc` mapped for the GPU, until three minutes after the last call. Otherwise the first
    // work after two idle seconds waits 0.1 to 0.3 s for them.
    void hold();
    // Runs what `encode` writes and waits for it. For loading; decoding has its own timed version.
    template <class F> void run(F encode) const {
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto* cb = queue->commandBuffer();
        auto* e = cb->computeCommandEncoder();
        encode(e);
        e->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
        if (cb->error()) throw std::runtime_error(cb->error()->localizedDescription()->utf8String());
    }
    NS::SharedPtr<MTL::Device> device;
    NS::SharedPtr<MTL::CommandQueue> queue;

private:
    NS::SharedPtr<MTL::ResidencySet> buffers_;
    std::thread holder_;
    std::mutex lock_;
    std::condition_variable wake_;
    std::chrono::steady_clock::time_point until_;
    bool stop_ = false;
};

// A safetensors file, mapped as one no-copy GPU buffer. Nothing is converted or written to disk.
class Checkpoint {
public:
    Checkpoint(Gpu& gpu, const std::string& path);
    ~Checkpoint();
    Checkpoint(const Checkpoint&) = delete;
    Checkpoint& operator=(const Checkpoint&) = delete;
    const Tensor& operator[](const std::string& name) const;
    const void* data(const std::string& name) const {
        return static_cast<const char*>(buffer->contents()) + (*this)[name].offset;
    }
    // Copies the tensors whose names contain none of `unused` to memory and lets go of the file. References to them
    // stay valid, with new offsets.
    void settle(Gpu& gpu, const std::vector<std::string>& unused);
    NS::SharedPtr<MTL::Buffer> buffer;

private:
    void* map_ = nullptr;
    size_t size_ = 0;
    std::map<std::string, Tensor> tensors_;
};
