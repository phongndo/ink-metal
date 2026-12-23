// The DFlash2 drafter: proposes candidates for the next seven tokens in one parallel block.
#pragma once
#include "dense.hpp"
#include "gpu.hpp"
#include "head.hpp"
#include "shaders/types.h"
#include <string>

class Drafter {
public:
    // `target` supplies the embedding. All arguments must outlive this object.
    // `ctx` is how many tokens the text may have.
    Drafter(Gpu& gpu, const Checkpoint& weights, const Checkpoint& target, const Head& head, uint32_t ctx);

    // Fill before committing a command buffer that uses it.
    DraftPass& pass() { return *static_cast<DraftPass*>(pass_->contents()); }
    // Adds `rows` tokens to the context, from pass().base on. `taps` is [rows][DRAFT_TAPS][HIDDEN] half. The first
    // `old` of them only matter to the layers that see the whole text.
    void encode_context(MTL::ComputeCommandEncoder* e, uint32_t rows, uint32_t old, MTL::Buffer* taps);
    // Drafts the tokens after pass().anchor at pass().position: the block's states, then its candidates and scores.
    void encode_block(MTL::ComputeCommandEncoder* e);
    void encode_choice(MTL::ComputeCommandEncoder* e);

    // Results: candidates by [depth][rank] and their scores [depth][rank of the token before][rank]. At depth 0
    // every rank stands for the anchor. Scores are logits: subtract nothing, divide by the temperature.
    const uint32_t* tokens() const { return static_cast<const uint32_t*>(token_->contents()); }
    const float* scores() const { return static_cast<const float*>(table_->contents()); }

private:
    struct Layer {
        uint32_t attention_taps = 0, qkv = 0, out = 0, mlp_taps = 0, up = 0, down = 0;
    };
    void bind(MTL::ComputeCommandEncoder* e, const std::string& tensor, NS::UInteger index) const;
    void rows(MTL::ComputeCommandEncoder* e, uint32_t n) const;
    void product(MTL::ComputeCommandEncoder* e, uint32_t id, uint32_t rows, const NS::SharedPtr<MTL::Buffer>& x,
                 const NS::SharedPtr<MTL::Buffer>& y) const;
    void convolve(MTL::ComputeCommandEncoder* e, const std::string& base) const;
    void join(MTL::ComputeCommandEncoder* e, const std::string& base, const std::string& norm) const;

    const Checkpoint &weights_, &target_;
    Dense dense_;
    const Head& head_;
    uint32_t mix_, context_[2], state_; // context: keys and values of layers 1 and 3, and of 0, 2 and 4
    Layer layers_[DRAFT_LAYERS];
    NS::SharedPtr<MTL::Library> library_, blocks_;
    NS::SharedPtr<MTL::ComputePipelineState> context_norm_, context_store_, embed_, conv_, join_, qkv_, attend_, heads_,
        gate_, scores_;
    NS::SharedPtr<MTL::Buffer> pass_, norms_, mixed_, context_x_, context_kv_[2], k_, v_, h_, x_, taps_, y_, products_,
        q_, part_, mass_, wide_, o_, best_, token_, raw_, z_, table_;
};
