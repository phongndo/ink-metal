#include "moe.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
constexpr uint32_t HIDDEN = 2304, INNER = 1152, EXPERTS = 128, TOP = 8, CHUNK = 16, FP4_LAYERS = 20;
constexpr uint32_t PARTS[] = {18, 1}; // of the router's columns, [many rows]
constexpr uint32_t MANY = 512;        // rows: enough chunks to keep all cores busy without parts
constexpr uint32_t SLICES = 8;        // lanes that group the pairs of an expert
constexpr uint32_t SEGMENT = 128;     // columns that share a scale when rounded
constexpr uint32_t SHARING = 2;       // SIMD groups that share decoded weights, as in the shader
constexpr uint32_t THREADS = 32, TILES = HIDDEN / 32, SUM_THREADS = 64;
// Threadgroups per item and per row, [rounded]. Up to 16 rows, both matrices of an expert share a dispatch.
constexpr uint32_t SIZES[2][2] = {{2 * TILES, HIDDEN / 4 / SUM_THREADS}, {TILES, HIDDEN / 4 / SUM_THREADS}};
constexpr size_t SIZE_BYTES = 12; // of the arguments of one indirect dispatch
// Bytes per tile with 4 and 5 bits per weight: with the scales as loaded, and in 4 bits.
constexpr size_t HANDOVER_BYTES = 16; // per item, as in the shader
constexpr size_t WHOLE[] = {THREADS * 36, THREADS * 44}, NARROW[] = {THREADS * 34, THREADS * 42};

} // namespace

Moe::Moe(Gpu& gpu, const Checkpoint& weights, uint32_t max_rows) : weights_(weights), max_rows_(max_rows) {
    if (max_rows == 0 || max_rows > 65536 / TOP) throw std::runtime_error("Moe: unsupported number of rows");
    library_ = NS::TransferPtr(gpu.library("moe"));
    auto make = [&](const char* n) { return NS::TransferPtr(gpu.pipeline(library_.get(), n)); };
    auto routing = [&](const char* n, bool many) {
        const auto constants = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
        constants->setConstantValue(&PARTS[many], MTL::DataTypeUInt, NS::UInteger(0));
        return NS::TransferPtr(gpu.pipeline(library_.get(), n, constants.get()));
    };
    for (const bool many : {false, true}) {
        score_[many] = routing("score", many);
        choose_[many] = routing("choose", many);
    }
    route_ = routing("route", false);
    combine_ = make("combine");
    round_ = make("round_rows");
    group_ = make("group");
    for (uint32_t i = 0; i < 4; i++) {
        const std::string name = std::string(i % 2 ? "down" : "up") + (i / 2 ? "_int5" : "_fp4") + "_rounded";
        rounded_expert_[i / 2][i % 2] = make(name.c_str());
    }
    few_expert_[0] = make("expert_fp4");
    few_expert_[1] = make("expert_int5");
    if (group_->maxTotalThreadsPerThreadgroup() < NS::UInteger(EXPERTS) * SLICES ||
        route_->threadExecutionWidth() != THREADS ||
        std::min(route_->maxTotalThreadsPerThreadgroup(), choose_[0]->maxTotalThreadsPerThreadgroup()) <
            CHUNK * THREADS)
        throw std::runtime_error("Moe: unsupported GPU");
    const auto layout = make("layout");
    const auto known = NS::TransferPtr(gpu.alloc(4));
    gpu.run([&](auto* e) {
        e->setComputePipelineState(layout.get());
        e->setBuffer(known.get(), 0, 0);
        e->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(THREADS, 1, 1));
    });
    if (*static_cast<uint32_t*>(known->contents()) != 1)
        throw std::runtime_error("Moe: this GPU lays out matrix registers in another way");

    const size_t pairs = size_t(max_rows) * TOP, chunks = (max_rows + CHUNK - 1) / CHUNK;
    logits_ = NS::TransferPtr(gpu.alloc(std::max(chunks * CHUNK, size_t(MANY) * PARTS[0]) * EXPERTS * 4, false));
    share_ = NS::TransferPtr(gpu.alloc(pairs * 4));
    experts_ = NS::TransferPtr(gpu.alloc(pairs * 2));
    bits_ = NS::TransferPtr(gpu.alloc(chunks * EXPERTS * 2 * 4, false));
    order_ = NS::TransferPtr(gpu.alloc(pairs * 2, false));
    items_ = NS::TransferPtr(gpu.alloc((EXPERTS + pairs / CHUNK) * 8, false)); // all but an expert's last are full
    sizes_ = NS::TransferPtr(gpu.alloc(2 * SIZE_BYTES, false));
    handover_ = NS::TransferPtr(gpu.alloc(EXPERTS * HANDOVER_BYTES, false));
    inner_ = NS::TransferPtr(gpu.alloc(pairs * INNER * 2, false));
    pairs_ = NS::TransferPtr(gpu.alloc(pairs * HIDDEN * 2, false));
    rounded_ = NS::TransferPtr(gpu.alloc(pairs * INNER, false)); // or max_rows * HIDDEN, which is less
    steps_ = NS::TransferPtr(gpu.alloc(pairs * INNER / SEGMENT * 4, false));
    unscale_ = NS::TransferPtr(gpu.alloc(layers_.size() * 2 * EXPERTS * 4));
    // Not from `alloc`, which would keep it.
    const auto whole = NS::TransferPtr(
        gpu.device->newBuffer(size_t(EXPERTS) * TILES * (HIDDEN / 64) * WHOLE[1], MTL::ResourceStorageModePrivate));
    if (!whole) throw std::runtime_error("Moe: out of memory");
    for (uint32_t l = 0; l < layers_.size(); l++) pack(gpu, l, whole.get());
}

// `whole` is scratch memory for a matrix.
void Moe::pack(Gpu& gpu, uint32_t layer, MTL::Buffer* whole) {
    const std::string p = "model.llm.layers." + std::to_string(layer) + ".mlp.";
    Layer& l = layers_[layer];
    l.gate = &weights_[p + "gate.weight"];
    l.bias = &weights_[p + "gate.bias"];
    l.five = layer >= FP4_LAYERS;
    auto make = [&](const char* n) { return NS::TransferPtr(gpu.pipeline(library_.get(), n)); };
    const auto largest = make("largest"), load = make(l.five ? "requantise" : "pack"),
               narrow = make(l.five ? "narrow_int5" : "narrow_fp4");
    for (uint32_t k = 0; k < 2; k++) {
        const std::string w = p + "experts." + (k ? "w2" : "w13") + "_weight";
        const Tensor &codes = weights_[w], &scales = weights_[w + "_scale"];
        if (codes.dtype != (l.five ? "F8_E4M3" : "U8")) throw std::runtime_error("unexpected type of " + w);
        auto* unscale = static_cast<float*>(unscale_->contents()) + size_t(layer * 2 + k) * EXPERTS;
        const uint32_t blocks = (k ? INNER : HIDDEN) / 16;
        if (l.five) {
            const uint32_t groups = HIDDEN * blocks / (THREADS * 64);
            std::fill_n(unscale, EXPERTS, 0.0F);
            gpu.run([&](auto* e) {
                e->setComputePipelineState(largest.get());
                e->setBuffer(weights_.buffer.get(), codes.offset, 0);
                e->setBuffer(weights_.buffer.get(), scales.offset, 1);
                e->setBuffer(unscale_.get(), size_t(layer * 2 + k) * EXPERTS * 4, 2);
                e->setBytes(&groups, sizeof groups, 3);
                e->dispatchThreadgroups(MTL::Size(size_t(EXPERTS) * groups, 1, 1), MTL::Size(THREADS, 1, 1));
            });
            // The largest weight is 15 times the largest scale, 448. The shader's decoding leaves out 32.
            for (uint32_t i = 0; i < EXPERTS; i++) unscale[i] *= 32.0F / (15 * 448);
        } else {
            const auto* top = static_cast<const float*>(weights_.data(w + "_amax"));
            const float d = *static_cast<const float*>(weights_.data(w + "_outer_scale_denominator"));
            for (uint32_t i = 0; i < EXPERTS; i++) unscale[i] = top[i] / d * 0x1p14F; // left out by the decoding, too
        }
        const uint32_t across = blocks / 4;
        const size_t tiles = size_t(EXPERTS) * TILES;
        l.weight[k] = NS::TransferPtr(gpu.alloc(tiles * across * NARROW[l.five], false));
        l.top[k] = NS::TransferPtr(gpu.alloc(tiles * THREADS, false));
        gpu.run([&](auto* e) {
            e->setComputePipelineState(load.get());
            e->setBuffer(weights_.buffer.get(), codes.offset, 0);
            e->setBuffer(weights_.buffer.get(), scales.offset, 1);
            e->setBuffer(whole, 0, 2);
            e->setBytes(&blocks, sizeof blocks, 3);
            e->setBuffer(unscale_.get(), size_t(layer * 2 + k) * EXPERTS * 4, 4);
            e->dispatchThreadgroups(MTL::Size(across, tiles, 1), MTL::Size(THREADS, 1, 1));
            e->memoryBarrier(MTL::BarrierScopeBuffers);
            e->setComputePipelineState(narrow.get());
            e->setBuffer(whole, 0, 0);
            e->setBuffer(l.weight[k].get(), 0, 1);
            e->setBuffer(l.top[k].get(), 0, 2);
            e->setBytes(&across, sizeof across, 3);
            e->dispatchThreadgroups(MTL::Size(tiles, 1, 1), MTL::Size(THREADS, 1, 1));
        });
    }
}

size_t Moe::scratch_bytes() const {
    size_t n = 0;
    for (const auto& b : {unscale_, logits_, share_, experts_, bits_, order_, items_, sizes_, handover_, inner_, pairs_,
                          rounded_, steps_})
        n += b->length();
    return n;
}

size_t Moe::weight_bytes() const {
    size_t n = 0;
    for (const auto& l : layers_)
        for (uint32_t k = 0; k < 2; k++) n += l.weight[k]->length() + l.top[k]->length();
    return n;
}

void Moe::encode(MTL::ComputeCommandEncoder* e, uint32_t layer, uint32_t rows, MTL::Buffer* x, size_t x_offset,
                 MTL::Buffer* y, size_t y_offset, MTL::Buffer* count, size_t count_offset) const {
    if (rows == 0 || rows > max_rows_) throw std::runtime_error("Moe: too many rows");
    const Layer& l = layers_.at(layer);
    MTL::Buffer* file = weights_.buffer.get();
    const uint32_t chunks = (rows + CHUNK - 1) / CHUNK;
    const bool rounded = chunks > 1, many = rows >= MANY;
    auto actual_rows = [&](NS::UInteger index) {
        if (count)
            e->setBuffer(count, count_offset, index);
        else
            e->setBytes(&rows, sizeof rows, index);
    };
    auto barrier = [&] { e->memoryBarrier(MTL::BarrierScopeBuffers); };
    auto round = [&](MTL::Buffer* from, size_t offset, uint32_t n, uint32_t part) {
        const uint32_t columns = part ? INNER : HIDDEN;
        e->setComputePipelineState(round_.get());
        e->setBuffer(from, offset, 0);
        e->setBuffer(rounded_.get(), 0, 1);
        e->setBuffer(steps_.get(), 0, 2);
        e->setBytes(&columns, sizeof columns, 3);
        e->dispatchThreadgroups(MTL::Size(n, 1, 1), MTL::Size(columns / SEGMENT * THREADS, 1, 1));
    };

    if (rounded) round(x, x_offset, rows, 0);
    e->setComputePipelineState(score_[many].get());
    e->setBuffer(file, l.gate->offset, 0);
    e->setBuffer(x, x_offset, 1);
    e->setBuffer(logits_.get(), 0, 2);
    actual_rows(3);
    e->dispatchThreadgroups(MTL::Size(chunks * PARTS[many] * (EXPERTS / 32), 1, 1), MTL::Size(THREADS, 1, 1));
    barrier();

    e->setBuffer(logits_.get(), 0, 0);
    e->setBuffer(file, l.bias->offset, 1);
    e->setBuffer(share_.get(), 0, 2);
    e->setBuffer(experts_.get(), 0, 3);
    if (chunks == 1) {
        e->setComputePipelineState(route_.get());
        e->setBuffer(order_.get(), 0, 4);
        e->setBuffer(items_.get(), 0, 5);
        e->setBuffer(sizes_.get(), 0, 6);
        actual_rows(7);
        e->setBytes(SIZES[0], sizeof SIZES[0], 8);
        e->setBuffer(handover_.get(), 0, 9);
        e->setThreadgroupMemoryLength(EXPERTS * 2 * 4, 0);
        e->setThreadgroupMemoryLength(CHUNK * 8, 1);
        e->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(std::max(rows, EXPERTS / THREADS) * THREADS, 1, 1));
    } else {
        e->setComputePipelineState(choose_[many].get());
        e->setBuffer(bits_.get(), 0, 4);
        actual_rows(5);
        e->dispatchThreadgroups(MTL::Size(chunks, 1, 1), MTL::Size(CHUNK * THREADS, 1, 1));
        barrier();
        e->setComputePipelineState(group_.get());
        e->setBuffer(bits_.get(), 0, 0);
        e->setBuffer(order_.get(), 0, 1);
        e->setBuffer(items_.get(), 0, 2);
        e->setBuffer(sizes_.get(), 0, 3);
        actual_rows(4);
        e->setBytes(SIZES[1], sizeof SIZES[1], 5);
        e->setThreadgroupMemoryLength(size_t(EXPERTS) * SLICES / THREADS * 8, 0);
        e->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(size_t(EXPERTS) * SLICES, 1, 1));
    }
    barrier();

    if (rounded) {
        for (uint32_t k = 0; k < 2; k++) {
            if (k) {
                round(inner_.get(), 0, rows * TOP, 1);
                barrier();
            }
            e->setComputePipelineState(rounded_expert_[l.five][k].get());
            e->setBuffer(l.weight[k].get(), 0, 0);
            e->setBuffer(unscale_.get(), size_t(layer * 2 + k) * EXPERTS * 4, 1);
            e->setBuffer(items_.get(), 0, 2);
            e->setBuffer(order_.get(), 0, 3);
            e->setBuffer(rounded_.get(), 0, 4);
            e->setBuffer(k ? pairs_.get() : inner_.get(), 0, 5);
            e->setBuffer(l.top[k].get(), 0, 6);
            e->setBuffer(steps_.get(), 0, 7);
            e->setThreadgroupMemoryLength(size_t(2) * SEGMENT * 32, 0); // two segments of a tile, in int8
            e->dispatchThreadgroups(sizes_.get(), 0, MTL::Size(THREADS * SHARING, 1, 1));
            barrier();
        }
    } else {
        MTL::Buffer* const all[] = {
            l.weight[0].get(), l.weight[1].get(), unscale_.get(), items_.get(),   order_.get(),   x,
            inner_.get(),      pairs_.get(),      l.top[0].get(), l.top[1].get(), handover_.get()};
        e->setComputePipelineState(few_expert_[l.five].get());
        for (NS::UInteger i = 0; i < std::size(all); i++) e->setBuffer(all[i], 0, i);
        e->setBufferOffset(size_t(layer * 2) * EXPERTS * 4, 2);
        e->setBufferOffset(x_offset, 5);
        e->dispatchThreadgroups(sizes_.get(), 0, MTL::Size(THREADS, 1, 1));
        barrier();
    }

    e->setComputePipelineState(combine_.get());
    e->setBuffer(pairs_.get(), 0, 0);
    e->setBuffer(share_.get(), 0, 1);
    e->setBuffer(y, y_offset, 2);
    e->dispatchThreadgroups(sizes_.get(), SIZE_BYTES, MTL::Size(SUM_THREADS, 1, 1));
}
