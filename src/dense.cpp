#include "dense.hpp"
#include "shaders/types.h"
#include <algorithm>
#include <stdexcept>

namespace {
constexpr uint32_t THREADS = 32, OUTPUTS = 32, COLUMNS = 64; // of a tile
constexpr uint32_t FEW = 16;                                 // rows, up to which inputs stay in half precision
constexpr uint32_t ROWS = 32, TEAM = 4; // of longer passes: rows per SIMD group, SIMD groups per threadgroup
constexpr uint32_t NARROW = 256;        // outputs
constexpr uint32_t SEGMENT = 128;       // columns of a rounded input that share a scale
constexpr size_t TILE_BYTES[] = {size_t(OUTPUTS) * COLUMNS, size_t(OUTPUTS) * (COLUMNS / 2 + 4)}; // [small]

struct DenseP {
    uint32_t columns, rows, width, x[3], stride;
};

// SIMD groups that share the columns of a tile: a product with few outputs has
// too few tiles to keep the GPU busy.
constexpr uint32_t split(bool narrow) {
    return narrow ? 16 : 2;
}

} // namespace

Dense::Dense(Gpu& gpu, const Checkpoint& weights) : gpu_(gpu), weights_(weights) {
    library_ = NS::TransferPtr(gpu.library("dense"));
    scale_ = NS::TransferPtr(gpu.pipeline(library_.get(), "dense_scale"));
    pack_[false] = NS::TransferPtr(gpu.pipeline(library_.get(), "dense_pack"));
    pack_[true] = NS::TransferPtr(gpu.pipeline(library_.get(), "dense_pack_small"));
    round_ = NS::TransferPtr(gpu.pipeline(library_.get(), "dense_round"));
    rounded_products_ = NS::TransferPtr(gpu.pipeline(library_.get(), "products_rounded"));
    for (const bool narrow : {false, true}) {
        const auto constants = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
        const uint32_t n = split(narrow);
        constants->setConstantValue(&n, MTL::DataTypeUInt, NS::UInteger(0));
        for (const bool small : {false, true})
            products_[small][narrow] =
                NS::TransferPtr(gpu.pipeline(library_.get(), small ? "products_small" : "products", constants.get()));
    }
    const auto layout = NS::TransferPtr(gpu.pipeline(library_.get(), "dense_layout"));
    const auto known = NS::TransferPtr(gpu.alloc(4));
    gpu.run([&](auto* e) {
        e->setComputePipelineState(layout.get());
        e->setBuffer(known.get(), 0, 0);
        e->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(THREADS, 1, 1));
    });
    if (*static_cast<uint32_t*>(known->contents()) != 1)
        throw std::runtime_error("Dense: this GPU lays out matrix registers in another way");
}

uint32_t Dense::add(const std::vector<Part>& parts, bool small) {
    Group g;
    g.small = small;
    for (const auto& p : parts) {
        const Tensor& t = weights_[p.tensor];
        if (t.dtype != "BF16" || t.shape.size() != 2 || t.shape[1] % COLUMNS || p.input > 2 ||
            (g.columns && t.shape[1] != g.columns))
            throw std::runtime_error("Dense: unsupported matrix " + p.tensor);
        g.columns = t.shape[1];
        g.offsets.push_back(g.width);
        g.width += (t.shape[0] + OUTPUTS - 1) / OUTPUTS * OUTPUTS;
    }
    if (parts.empty()) throw std::runtime_error("Dense: no matrices");
    const uint32_t tiles = g.width / OUTPUTS, steps = g.columns / COLUMNS;
    g.weight = NS::TransferPtr(gpu_.alloc(size_t(tiles) * steps * TILE_BYTES[small], false));
    g.scale = NS::TransferPtr(gpu_.alloc(size_t(g.width) * 4));
    g.input = NS::TransferPtr(gpu_.alloc(tiles));
    std::fill_n(static_cast<float*>(g.scale->contents()), g.width, 0.0F);
    for (size_t i = 0; i < parts.size(); i++) {
        const Tensor& t = weights_[parts[i].tensor];
        const uint32_t size[2] = {g.columns, t.shape[0]}, first = g.offsets[i] / OUTPUTS;
        const uint32_t n = (t.shape[0] + OUTPUTS - 1) / OUTPUTS;
        std::fill_n(static_cast<uint8_t*>(g.input->contents()) + first, n, uint8_t(parts[i].input));
        gpu_.run([&](auto* e) {
            e->setComputePipelineState(scale_.get());
            e->setBuffer(weights_.buffer.get(), t.offset, 0);
            e->setBuffer(g.scale.get(), size_t(g.offsets[i]) * 4, 1);
            e->setBytes(&g.columns, 4, 2);
            e->dispatchThreads(MTL::Size(t.shape[0], 1, 1), MTL::Size(THREADS, 1, 1));
            e->memoryBarrier(MTL::BarrierScopeBuffers);
            e->setComputePipelineState(pack_[small].get());
            e->setBuffer(g.weight.get(), size_t(first) * steps * TILE_BYTES[small], 2);
            e->setBytes(size, sizeof size, 3);
            e->dispatchThreadgroups(MTL::Size(steps, n, 1), MTL::Size(THREADS, 1, 1));
        });
    }
    // Room for the rounded inputs of the largest group; groups run one after
    // another.
    const uint32_t inputs = 1U + *std::max_element(static_cast<const uint8_t*>(g.input->contents()),
                                                   static_cast<const uint8_t*>(g.input->contents()) + tiles);
    const size_t values = small ? 0 : size_t(MAX_ROWS) * inputs * g.columns;
    if (values > (rounded_ ? rounded_->length() : 0)) {
        rounded_ = NS::TransferPtr(gpu_.alloc(values, false));
        steps_ =
            NS::TransferPtr(gpu_.alloc((values + SEGMENT - 1) / SEGMENT * 4 + size_t(MAX_ROWS) * inputs * 4, false));
    }
    groups_.push_back(std::move(g));
    return uint32_t(groups_.size() - 1);
}

size_t Dense::weight_bytes() const {
    size_t n = 0;
    for (const auto& g : groups_) n += g.weight->length() + g.scale->length() + g.input->length();
    return n;
}

void Dense::encode(MTL::ComputeCommandEncoder* e, uint32_t id, uint32_t rows, MTL::Buffer* x, const size_t x_offsets[3],
                   MTL::Buffer* y, size_t y_offset, uint32_t stride) const {
    const Group& g = groups_.at(id);
    DenseP p{g.columns, rows, g.width, {}, stride ? stride : g.columns};
    for (uint32_t i = 0; i < 3; i++) p.x[i] = uint32_t(x_offsets[i] / 2);
    const bool few_rows = rows <= FEW, narrow = g.columns > COLUMNS && g.width <= NARROW;
    if (g.small && !few_rows) throw std::runtime_error("Dense: too many rows");
    if (!few_rows) {
        const uint32_t inputs =
            1U + *std::max_element(static_cast<const uint8_t*>(g.input->contents()),
                                   static_cast<const uint8_t*>(g.input->contents()) + g.input->length());
        const uint32_t segments = (g.columns + SEGMENT - 1) / SEGMENT;
        e->setComputePipelineState(round_.get());
        e->setBuffer(x, 0, 0);
        e->setBuffer(rounded_.get(), 0, 1);
        e->setBuffer(steps_.get(), 0, 2);
        e->setBytes(&p, sizeof p, 3);
        e->dispatchThreadgroups(MTL::Size(segments, rows, inputs), MTL::Size(THREADS, 1, 1));
        e->memoryBarrier(MTL::BarrierScopeBuffers);
    }
    e->setComputePipelineState(few_rows ? products_[g.small][narrow].get() : rounded_products_.get());
    e->setBuffer(g.weight.get(), 0, 0);
    e->setBuffer(g.scale.get(), 0, 1);
    e->setBuffer(g.input.get(), 0, 2);
    e->setBuffer(few_rows ? x : rounded_.get(), 0, 3);
    e->setBuffer(y, y_offset, 4);
    e->setBuffer(steps_.get(), 0, 6);
    e->setBytes(&p, sizeof p, 5);
    const uint32_t tiles = g.width / OUTPUTS;
    if (few_rows) {
        const size_t threads = size_t(split(narrow)) * THREADS;
        e->setThreadgroupMemoryLength((threads - THREADS) * 64, 0);
        e->dispatchThreadgroups(MTL::Size(1, tiles, 1), MTL::Size(threads, 1, 1));
    } else // rows vary fastest: they reuse the weights of a tile while these are in the cache
        e->dispatchThreadgroups(MTL::Size((rows + TEAM * ROWS - 1) / (TEAM * ROWS), tiles, 1),
                                MTL::Size(TEAM * THREADS, 1, 1));
}
