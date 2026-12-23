#include "attend.hpp"
#include <algorithm>
#include <stdexcept>

namespace {
constexpr uint32_t BLOCK_ROWS = 16, SHARE = HEADS / KV_HEADS;
constexpr uint32_t SHARED = 2;  // blocks per threadgroup: reads per key against an even load
constexpr uint32_t SPLITS = 12; // a sliding window with 16 rows touches up to 10 spans of keys: none waits for another

bool layout_known(Gpu& gpu, MTL::ComputePipelineState* check) {
    const auto known = NS::TransferPtr(gpu.alloc(4));
    gpu.run([&](auto* e) {
        e->setComputePipelineState(check);
        e->setBuffer(known.get(), 0, 0);
        e->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(32, 1, 1));
    });
    return *static_cast<const uint32_t*>(known->contents()) == 1;
}
} // namespace

Attend::Attend(Gpu& gpu) {
    library_ = NS::TransferPtr(gpu.library("attend"));
    for (const bool tree : {false, true})
        for (const bool joined : {false, true}) {
            const auto c = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
            c->setConstantValue(&joined, MTL::DataTypeBool, NS::UInteger(0));
            c->setConstantValue(&tree, MTL::DataTypeBool, 1);
            attend_[tree][joined] = NS::TransferPtr(gpu.pipeline(library_.get(), "attend", c.get()));
            if (attend_[tree][joined]->maxTotalThreadsPerThreadgroup() < NS::UInteger(SHARED) * SHARE * 32)
                throw std::runtime_error("Attend: unsupported GPU");
        }
    gate_ = NS::TransferPtr(gpu.pipeline(library_.get(), "gate_heads"));
    if (!layout_known(gpu, NS::TransferPtr(gpu.pipeline(library_.get(), "attend_layout")).get()))
        throw std::runtime_error("Attend: this GPU lays out matrix registers in another way");
    const size_t heads = size_t(BLOCK_ROWS) * SPLITS * HEADS; // rows and splits trade places
    part_ = NS::TransferPtr(gpu.alloc(heads * HEAD_DIM * 4, false));
    mass_ = NS::TransferPtr(gpu.alloc(heads * 4, false));
}

void Attend::encode(MTL::ComputeCommandEncoder* e, const Buffers& b, uint32_t rows, uint32_t cap, uint32_t window,
                    uint32_t width) const {
    // A SIMD group takes 16 rows of one head; those of a threadgroup read the same keys at about the same time.
    const uint32_t blocks = (rows + BLOCK_ROWS - 1) / BLOCK_ROWS, shared = std::min(blocks, SHARED);
    const uint32_t groups = (blocks + shared - 1) / shared, splits = std::max(1U, SPLITS / blocks);
    const AttnP p{cap, window, splits, width};
    const bool tree = static_cast<const Pass*>(b.pass->contents())->tree;
    MTL::Buffer* const all[] = {b.q, b.r, b.kv, b.kv, b.rel, part_.get(), mass_.get(), b.pass};
    const size_t offsets[] = {0, 0, b.k, b.v, 0, 0, 0, 0};
    for (NS::UInteger i = 0; i < 8; i++) e->setBuffer(all[i], offsets[i], i);
    e->setBytes(&p, sizeof p, 8);
    e->setBuffer(b.products, 0, 9);
    e->setBuffer(b.heads, 0, 10);
    e->setComputePipelineState(attend_[tree][splits == 1].get());
    if (tree) e->setThreadgroupMemoryLength(size_t(shared) * SHARE * 2048, 0);
    e->dispatchThreadgroups(MTL::Size(groups, KV_HEADS, splits), MTL::Size(NS::UInteger(shared) * SHARE * 32, 1, 1));
    if (splits == 1) return;
    e->memoryBarrier(MTL::BarrierScopeBuffers);
    e->setComputePipelineState(gate_.get());
    e->dispatchThreads(MTL::Size(HEAD_DIM / 4, size_t(rows) * HEADS, 1), MTL::Size(HEAD_DIM / 4, 4, 1));
}
