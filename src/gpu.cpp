#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include "gpu.hpp"
#include "assets.hpp"
#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static std::string message(NS::Error* e) {
    return e ? e->localizedDescription()->utf8String() : "unknown error";
}

Gpu::Gpu() : device(NS::TransferPtr(MTL::CreateSystemDefaultDevice())) {
    if (!device) throw std::runtime_error("no Metal device");
    queue = NS::TransferPtr(device->newCommandQueue());
    const auto d = NS::TransferPtr(MTL::ResidencySetDescriptor::alloc()->init());
    NS::Error* error = nullptr;
    buffers_ = NS::TransferPtr(device->newResidencySet(d.get(), &error));
    if (!buffers_) throw std::runtime_error(message(error));
}

Gpu::~Gpu() {
    {
        const std::scoped_lock guard(lock_);
        stop_ = true;
    }
    wake_.notify_one();
    if (holder_.joinable()) holder_.join();
}

void Gpu::hold() {
    {
        const std::scoped_lock guard(lock_);
        until_ = std::chrono::steady_clock::now() + std::chrono::minutes(3);
    }
    if (holder_.joinable()) {
        wake_.notify_one();
        return;
    }
    buffers_->commit();
    buffers_->requestResidency();
    queue->addResidencySet(buffers_.get());
    // macOS drops the mapping after a second or two without work, even of a residency set, unless asked again.
    holder_ = std::thread([this] {
        std::unique_lock guard(lock_);
        while (!stop_) {
            if (std::chrono::steady_clock::now() < until_) {
                buffers_->requestResidency();
                wake_.wait_for(guard, std::chrono::milliseconds(500));
            } else {
                wake_.wait(guard);
            }
        }
    });
}

MTL::Library* Gpu::compile(const std::string& source) {
    auto options = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
    options->setLanguageVersion(MTL::LanguageVersion4_0);
    NS::Error* error = nullptr;
    auto* lib = device->newLibrary(NS::String::string(source.c_str(), NS::UTF8StringEncoding), options.get(), &error);
    if (!lib) throw std::runtime_error(message(error));
    return lib;
}

MTL::Library* Gpu::library(const std::string& shader) {
    return compile(shader_source(shader));
}

MTL::ComputePipelineState* Gpu::pipeline(MTL::Library* lib, const char* name,
                                         const MTL::FunctionConstantValues* constants) {
    NS::Error* error = nullptr;
    auto* id = NS::String::string(name, NS::UTF8StringEncoding);
    auto fn = NS::TransferPtr(constants ? lib->newFunction(id, constants, &error) : lib->newFunction(id));
    if (!fn) throw std::runtime_error(std::string("no kernel ") + name + ": " + message(error));
    auto* p = device->newComputePipelineState(fn.get(), &error);
    if (!p) throw std::runtime_error(std::string(name) + ": " + message(error));
    return p;
}

MTL::Buffer* Gpu::alloc(size_t bytes, bool shared) {
    auto* b = device->newBuffer(bytes, (shared ? MTL::ResourceStorageModeShared : MTL::ResourceStorageModePrivate) |
                                           MTL::ResourceHazardTrackingModeUntracked);
    if (!b) throw std::runtime_error("GPU allocation failed");
    buffers_->addAllocation(b);
    return b;
}

// Just enough JSON for a safetensors header, whose layout is fixed.
static std::map<std::string, Tensor> parse_header(const char* p, const char* end, size_t base) {
    std::map<std::string, Tensor> out;
    auto fail = [] { throw std::runtime_error("bad safetensors header"); };
    auto skip = [&] {
        while (p < end && strchr(" ,:\n\t", *p)) p++;
        if (p >= end) fail();
    };
    auto text = [&] {
        skip();
        if (*p != '"') fail();
        const char* s = ++p;
        while (p < end && *p != '"') p += *p == '\\' ? 2 : 1;
        if (p >= end) fail();
        return std::string(s, p++);
    };
    auto numbers = [&] {
        std::vector<size_t> v;
        skip();
        if (*p++ != '[') fail();
        for (skip(); *p != ']'; skip()) {
            char* next = nullptr;
            v.push_back(strtoull(p, &next, 10));
            if (next == p) fail();
            p = next;
        }
        p++;
        return v;
    };
    skip();
    if (*p++ != '{') fail();
    for (skip(); *p != '}'; skip()) {
        const std::string name = text();
        skip();
        if (*p++ != '{') fail();
        Tensor t;
        for (skip(); *p != '}'; skip()) {
            const std::string key = text();
            if (key == "shape") {
                for (size_t n : numbers()) t.shape.push_back(uint32_t(n));
            } else if (key == "data_offsets") {
                const auto v = numbers();
                if (v.size() != 2 || v[1] < v[0]) fail();
                t.offset = base + v[0];
                t.bytes = v[1] - v[0];
            } else {
                const std::string value = text();
                if (key == "dtype") t.dtype = value;
            }
        }
        p++;
        if (name != "__metadata__") out.emplace(name, std::move(t));
    }
    return out;
}

Checkpoint::Checkpoint(Gpu& gpu, const std::string& path) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat st{};
    if (fd < 0 || fstat(fd, &st) || st.st_size < 8) throw std::runtime_error("cannot read " + path);
    size_ = size_t(st.st_size);
    map_ = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (map_ == MAP_FAILED) throw std::runtime_error("cannot map " + path);
    uint64_t header = 0;
    memcpy(&header, map_, 8);
    if (header > size_ - 8) throw std::runtime_error("bad safetensors header");
    const char* text = static_cast<const char*>(map_) + 8;
    tensors_ = parse_header(text, text + header, 8 + header);
    for (const auto& [name, t] : tensors_)
        if (t.offset + t.bytes > size_) throw std::runtime_error("truncated checkpoint at " + name);
    const size_t page = size_t(getpagesize());
    buffer = NS::TransferPtr(
        gpu.device->newBuffer(map_, (size_ + page - 1) / page * page,
                              MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked, nullptr));
    if (!buffer) throw std::runtime_error("cannot map the checkpoint for the GPU");
}

Checkpoint::~Checkpoint() {
    buffer.reset();
    if (map_) munmap(map_, size_);
}

void Checkpoint::settle(Gpu& gpu, const std::vector<std::string>& unused) {
    std::erase_if(tensors_, [&](const auto& t) {
        return std::ranges::any_of(unused, [&](const std::string& s) { return t.first.find(s) != std::string::npos; });
    });
    size_t bytes = 0;
    for (const auto& [name, t] : tensors_) bytes += (t.bytes + 255) / 256 * 256;
    const auto kept = NS::TransferPtr(gpu.alloc(bytes));
    size_t at = 0;
    for (auto& [name, t] : tensors_) {
        memcpy(static_cast<char*>(kept->contents()) + at, static_cast<const char*>(map_) + t.offset, t.bytes);
        t.offset = at;
        at += (t.bytes + 255) / 256 * 256;
    }
    buffer = kept;
    munmap(map_, size_);
    map_ = nullptr;
}

const Tensor& Checkpoint::operator[](const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("missing tensor " + name);
    return it->second;
}
