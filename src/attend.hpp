// Attention over the stored keys and values, on the matrix unit.
#pragma once
#include "gpu.hpp"
#include "shaders/types.h"

class Attend {
public:
    explicit Attend(Gpu& gpu);
    struct Buffers {
        MTL::Buffer *q, *r;    // [row][head][HEAD_DIM or REL_DIM] half
        MTL::Buffer* kv;       // holds keys and values, [KV head][key][HEAD_DIM] half each,
        size_t k, v;           // from these bytes on
        MTL::Buffer* rel;      // [distance][REL_DIM] half
        MTL::Buffer* pass;     // Pass
        MTL::Buffer* products; // [row][width] half, for the sink and the gate
        MTL::Buffer* heads;    // the result, [row][head][HEAD_DIM] half
    };
    // Keys per head: `cap` are stored, a multiple of 32 as keys are read 32 at a time; `window` can be seen, or all if
    // 0, and then the stored keys are not a ring. The encoder needs a barrier before and after.
    void encode(MTL::ComputeCommandEncoder* e, const Buffers& b, uint32_t rows, uint32_t cap, uint32_t window,
                uint32_t width) const;

private:
    NS::SharedPtr<MTL::Library> library_;
    NS::SharedPtr<MTL::ComputePipelineState> attend_[2][2], gate_; // [tree][one threadgroup sees all keys]
    NS::SharedPtr<MTL::Buffer> part_, mass_;
};
