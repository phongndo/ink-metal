// The output head: the tokens with the largest logits, found without reading the whole unembedding.
#pragma once
#include "gpu.hpp"

class Head {
public:
    static constexpr uint32_t KEEP = 128, ROWS = 16; // candidates per row, and rows per call
    // Encodes the unembedding with the help of src/head.basis (tools/research/head_basis.py). `weights` must outlive
    // this.
    Head(Gpu& gpu, const Checkpoint& weights);

    struct Noise { // for sampling, as in noise.hpp; none if the temperature is 0
        float temperature = 0;
        uint32_t seed = 0;
        MTL::Buffer* position = nullptr; // of each row's token, uint32 each; the noise is that of the next position
        size_t offset = 0;
    };
    struct Out {
        MTL::Buffer* token;    // [rows, count] uint32: the candidates, largest logit first; ~0 after the last one
        MTL::Buffer* logit;    // [rows, count] float: their exact logits before the soft cap
        MTL::Buffer* chosen;   // [rows] uint32: the largest logit, or with noise a sample
        uint32_t count = KEEP; // at most KEEP
    };
    // Reads [rows, 2304] half. Calls share buffers: one must have run before the next one starts. The encoder needs a
    // barrier before and after.
    void encode(MTL::ComputeCommandEncoder* e, uint32_t rows, MTL::Buffer* x, size_t x_offset, const Noise& noise,
                const Out& out) const;
    [[nodiscard]] size_t code_bytes() const { return codes_->length(); }

private:
    const Checkpoint& weights_;
    const Tensor* unembed_; // Checkpoint::settle moves it
    NS::SharedPtr<MTL::ComputePipelineState> prepare_, screen_, finish_;
    NS::SharedPtr<MTL::Buffer> basis_, codes_, x_, z_, state_, score_, top_;
};
