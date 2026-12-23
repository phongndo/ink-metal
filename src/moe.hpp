// The mixture-of-experts step of one layer visit: routing, the routed experts and their weighted sum.
#pragma once
#include "gpu.hpp"
#include <array>

class Moe {
public:
    // Copies the expert weights into the order the GPU reads fastest (see weight_bytes); the router stays in the
    // checkpoint, which must outlive this object. Scales of the blocks get 4 bits, which 0.6% of the NVFP4 blocks do
    // not fit. The last four layers are stored as MXFP8 and rounded to 5-bit integers with such scales. Passes of more
    // than 16 rows round weights and inputs to int8.
    Moe(Gpu& gpu, const Checkpoint& weights, uint32_t max_rows);
    // Reads x, [rows, 2304] half and already normalised; writes y, [rows, 2304] half. The encoder must be concurrent,
    // with a buffer barrier before and after. Visits share scratch memory, so two of them must not overlap either. If
    // `count` is given, it holds the actual number of rows (uint32), at most `rows`, when the GPU gets there.
    void encode(MTL::ComputeCommandEncoder* e, uint32_t layer, uint32_t rows, MTL::Buffer* x, size_t x_offset,
                MTL::Buffer* y, size_t y_offset, MTL::Buffer* count = nullptr, size_t count_offset = 0) const;
    // Results of the last visit, for tests, by (row, rank).
    const uint16_t* experts() const { return static_cast<const uint16_t*>(experts_->contents()); }
    const float* shares() const { return static_cast<const float*>(share_->contents()); }
    size_t scratch_bytes() const;
    size_t weight_bytes() const;

private:
    struct Layer {
        const Tensor *gate, *bias;
        bool five;                            // bits per weight, not NVFP4
        NS::SharedPtr<MTL::Buffer> weight[2]; // up and gate projections, down projection
        NS::SharedPtr<MTL::Buffer> top[2];    // the largest scale of each output
    };
    void pack(Gpu& gpu, uint32_t layer, MTL::Buffer* whole);
    const Checkpoint& weights_;
    uint32_t max_rows_;
    std::array<Layer, 24> layers_{};
    NS::SharedPtr<MTL::Library> library_;
    NS::SharedPtr<MTL::ComputePipelineState> score_[2], choose_[2], route_, group_, combine_, round_, few_expert_[2],
        rounded_expert_[2][2]; // [5 bits][down]
    NS::SharedPtr<MTL::Buffer> unscale_, logits_, share_, experts_, bits_, order_, items_, sizes_, handover_, inner_,
        pairs_, rounded_, steps_;
};
