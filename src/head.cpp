#include "head.hpp"
#include "assets.hpp"
#include "shaders/types.h"
#include <stdexcept>

namespace {
constexpr uint32_t AXES = 128, SPAN = 96, BLOCKS = (VALID_TOKENS + SPAN - 1) / SPAN; // as in head.metal
constexpr uint32_t THREADS = 32, STATE_BYTES = 16;
constexpr size_t BLOCK_BYTES = size_t(SPAN) * (HIDDEN / 8 + AXES / 2 + 4);

struct HeadP {
    uint32_t rows, seed, count;
    float temperature;
};

// What tools/research/head_basis.py writes: axes of the output states as int8 with a factor each, the mean square of
// the states along each axis, and what they have beyond the axes in each column.
struct Basis {
    float unit[AXES], weight[AXES], energy[HIDDEN];
    int8_t axis[AXES][HIDDEN];
};

} // namespace

Head::Head(Gpu& gpu, const Checkpoint& weights) : weights_(weights), unembed_(&weights["model.llm.unembed.weight"]) {
    const auto& shape = unembed_->shape;
    if (unembed_->dtype != "BF16" || shape.size() != 2 || shape[0] < VALID_TOKENS || shape[1] != HIDDEN)
        throw std::runtime_error("Head: unsupported unembedding");
    const auto library = NS::TransferPtr(gpu.library("head"));
    prepare_ = NS::TransferPtr(gpu.pipeline(library.get(), "prepare"));
    screen_ = NS::TransferPtr(gpu.pipeline(library.get(), "screen"));
    finish_ = NS::TransferPtr(gpu.pipeline(library.get(), "finish"));
    const auto layout = NS::TransferPtr(gpu.pipeline(library.get(), "head_layout")),
               encode_token = NS::TransferPtr(gpu.pipeline(library.get(), "encode_token"));

    const std::string_view file = head_basis();
    if (file.size() != sizeof(Basis)) throw std::runtime_error("Head: head.basis has another size");
    basis_ = NS::TransferPtr(gpu.alloc(sizeof(Basis)));
    memcpy(basis_->contents(), file.data(), file.size());
    codes_ = NS::TransferPtr(gpu.alloc(BLOCKS * BLOCK_BYTES, false));
    x_ = NS::TransferPtr(gpu.alloc(size_t(ROWS) * HIDDEN, false));
    z_ = NS::TransferPtr(gpu.alloc(size_t(ROWS) * AXES, false));
    state_ = NS::TransferPtr(gpu.alloc(size_t(ROWS) * STATE_BYTES, false));
    score_ = NS::TransferPtr(gpu.alloc(size_t(ROWS) * BLOCKS * SPAN * 2, false));
    top_ = NS::TransferPtr(gpu.alloc(size_t(ROWS) * BLOCKS * 2, false));

    const auto known = NS::TransferPtr(gpu.alloc(4));
    gpu.run([&](auto* e) {
        e->setComputePipelineState(layout.get());
        e->setBuffer(known.get(), 0, 0);
        e->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(THREADS, 1, 1));
        e->setComputePipelineState(encode_token.get());
        e->setBuffer(weights.buffer.get(), unembed_->offset, 0);
        e->setBuffer(basis_.get(), offsetof(Basis, axis), 1);
        e->setBuffer(basis_.get(), offsetof(Basis, unit), 2);
        e->setBuffer(basis_.get(), offsetof(Basis, weight), 3);
        e->setBuffer(basis_.get(), offsetof(Basis, energy), 4);
        e->setBuffer(codes_.get(), 0, 5);
        e->dispatchThreadgroups(MTL::Size(VALID_TOKENS, 1, 1), MTL::Size(THREADS, 1, 1));
    });
    if (*static_cast<uint32_t*>(known->contents()) != 1)
        throw std::runtime_error("Head: this GPU lays out matrix registers in another way");
}

void Head::encode(MTL::ComputeCommandEncoder* e, uint32_t rows, MTL::Buffer* x, size_t x_offset, const Noise& noise,
                  const Out& out) const {
    if (rows == 0 || rows > ROWS || out.count > KEEP) throw std::runtime_error("Head: too many rows or tokens");
    const HeadP p{rows, noise.seed, out.count, noise.temperature};
    MTL::Buffer* position = noise.temperature > 0 ? noise.position : top_.get(); // not read without noise
    const size_t position_offset = noise.temperature > 0 ? noise.offset : 0;

    e->setComputePipelineState(prepare_.get());
    e->setBuffer(x, x_offset, 0);
    e->setBuffer(basis_.get(), offsetof(Basis, axis), 1);
    e->setBuffer(basis_.get(), offsetof(Basis, unit), 2);
    e->setBuffer(x_.get(), 0, 3);
    e->setBuffer(z_.get(), 0, 4);
    e->setBuffer(state_.get(), 0, 5);
    e->dispatchThreadgroups(MTL::Size(rows, 1, 1), MTL::Size(HIDDEN / 4, 1, 1));
    e->memoryBarrier(MTL::BarrierScopeBuffers);

    e->setComputePipelineState(screen_.get());
    MTL::Buffer* const read[] = {codes_.get(), x_.get(), z_.get(), state_.get(), score_.get(), top_.get()};
    for (NS::UInteger i = 0; i < 6; i++) e->setBuffer(read[i], 0, i);
    e->setBytes(&p, sizeof p, 6);
    e->setBuffer(position, position_offset, 7);
    e->dispatchThreadgroups(MTL::Size(BLOCKS, 1, 1), MTL::Size(THREADS, 1, 1));
    e->memoryBarrier(MTL::BarrierScopeBuffers);

    e->setComputePipelineState(finish_.get());
    e->setBuffer(weights_.buffer.get(), unembed_->offset, 0);
    e->setBuffer(x, x_offset, 1);
    e->setBuffer(score_.get(), 0, 2);
    e->setBuffer(top_.get(), 0, 3);
    e->setBuffer(out.token, 0, 4);
    e->setBuffer(out.logit, 0, 5);
    e->setBuffer(out.chosen, 0, 6);
    e->setBytes(&p, sizeof p, 7);
    e->setBuffer(position, position_offset, 8);
    e->dispatchThreadgroups(MTL::Size(rows, 1, 1), MTL::Size(512, 1, 1));
}
