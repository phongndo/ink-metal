#include "draft.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace {
constexpr uint32_t SPLITS = 16, KEYS = 768; // at most so many threadgroups share the keys of a head, about so many each
constexpr uint32_t FULL = 0, SLIDING = 1;   // layers 1 and 3 see the whole text, 0, 2 and 4 a window
constexpr uint32_t COUNT[] = {DRAFT_LAYERS / 2, DRAFT_LAYERS - DRAFT_LAYERS / 2}, FIRST[] = {1, 0};
constexpr float TURN[] = {-19.931568569324174F / 64, -13.287712379549449F / 64}; // rotary bases of 1e6 and 1e4
constexpr size_t FROM_START[] = {0, 0, 0};

std::string layer(uint32_t i, const char* tensor) {
    return "layers." + std::to_string(i) + "." + tensor;
}

void barrier(MTL::ComputeCommandEncoder* e) {
    e->memoryBarrier(MTL::BarrierScopeBuffers);
}
} // namespace

Drafter::Drafter(Gpu& gpu, const Checkpoint& weights, const Checkpoint& target, const Head& head, uint32_t ctx)
    : weights_(weights), target_(target), dense_(gpu, weights), head_(head) {
    library_ = NS::TransferPtr(gpu.library("draft"));
    auto make = [&](const char* n) { return NS::TransferPtr(gpu.pipeline(library_.get(), n)); };
    context_norm_ = make("context_norm");
    context_store_ = make("context_store");
    embed_ = make("draft_embed");
    conv_ = make("draft_conv");
    join_ = make("draft_join");
    qkv_ = make("draft_qkv");
    blocks_ = NS::TransferPtr(gpu.library("attend"));
    attend_ = NS::TransferPtr(gpu.pipeline(blocks_.get(), "attend_block"));
    heads_ = make("draft_heads");
    gate_ = make("draft_gate");
    scores_ = make("draft_table");

    mix_ = dense_.add({{"fc.weight", 0}});
    std::vector<Dense::Part> context[2];
    for (uint32_t i = 0; i < DRAFT_LAYERS; i++) {
        for (const char* name : {"self_attn.k_proj.weight", "self_attn.v_proj.weight"})
            context[i % 2 ? FULL : SLIDING].push_back({layer(i, name), 0});
        Layer& l = layers_[i];
        l.attention_taps = dense_.add({{layer(i, "attention_conv.kernel_projection.weight"), 0}});
        l.qkv = dense_.add({{layer(i, "self_attn.q_proj.weight"), 0},
                            {layer(i, "self_attn.k_proj.weight"), 0},
                            {layer(i, "self_attn.v_proj.weight"), 0}},
                           true);
        l.out = dense_.add({{layer(i, "self_attn.o_proj.weight"), 0}}, true);
        l.mlp_taps = dense_.add({{layer(i, "mlp_conv.kernel_projection.weight"), 0}});
        l.up = dense_.add({{layer(i, "mlp.gate_proj.weight"), 0}, {layer(i, "mlp.up_proj.weight"), 0}}, true);
        l.down = dense_.add({{layer(i, "mlp.down_proj.weight"), 0}}, true); // guesses need not be exact
    }
    for (const uint32_t i : {FULL, SLIDING}) context_[i] = dense_.add(context[i]);
    state_ = dense_.add({{"candidate_selector.hidden_projection.weight", 0}});

    auto buffer = [&](size_t rows, size_t width, size_t element) {
        return NS::TransferPtr(gpu.alloc(rows * width * element));
    };
    constexpr size_t B = DRAFT_BLOCK, HEAD_ROWS = B * DRAFT_HEADS;
    pass_ = NS::TransferPtr(gpu.alloc(sizeof(DraftPass)));
    norms_ = buffer(DRAFT_LAYERS, HEAD_DIM, 2);
    for (uint32_t i = 0; i < DRAFT_LAYERS; i++)
        memcpy(static_cast<uint16_t*>(norms_->contents()) + size_t(i) * HEAD_DIM,
               weights.data(layer(i, "self_attn.k_norm.weight")), size_t(HEAD_DIM) * 2);
    mixed_ = buffer(MAX_ROWS, HIDDEN, 2);
    context_x_ = buffer(MAX_ROWS, HIDDEN, 2);
    for (const uint32_t i : {FULL, SLIDING}) context_kv_[i] = buffer(MAX_ROWS, size_t(COUNT[i]) * 2 * KV_DIM, 2);
    uint32_t end = 0;
    for (uint32_t i = 0; i < DRAFT_LAYERS; i++) {
        const uint32_t kind = i % 2 ? FULL : SLIDING,
                       cap = kind == FULL ? (ctx + DRAFT_BLOCK + 31) / 32 * 32 : uint32_t(DRAFT_RING);
        pass().layer[i] = {end, cap, kind == FULL ? UINT32_MAX : uint32_t(DRAFT_WINDOW), TURN[kind]};
        end += cap * KV_HEADS;
    }
    k_ = buffer(end, HEAD_DIM, 2);
    v_ = buffer(end, HEAD_DIM, 2);
    h_ = buffer(B, HIDDEN, 4);
    x_ = buffer(B, HIDDEN, 2);
    taps_ = buffer(B, size_t(DRAFT_GROUPS) * 4, 2);
    y_ = buffer(B, HIDDEN, 2);
    products_ = buffer(B, size_t(DRAFT_HEADS + 2 * KV_HEADS) * HEAD_DIM, 2);
    q_ = buffer(HEAD_ROWS, HEAD_DIM, 2);
    part_ = buffer(HEAD_ROWS * SPLITS, HEAD_DIM, 4);
    mass_ = buffer(HEAD_ROWS, SPLITS, 4);
    wide_ = buffer(B, size_t(DRAFT_INNER) * 2, 2);
    o_ = buffer(B, DRAFT_INNER, 2);
    best_ = buffer(DRAFT_DEPTH, 1, 4);
    token_ = buffer(DRAFT_DEPTH, DRAFT_TOP, 4);
    raw_ = buffer(DRAFT_DEPTH, DRAFT_TOP, 4);
    z_ = buffer(DRAFT_DEPTH, DRAFT_RANK, 2);
    table_ = buffer(DRAFT_DEPTH, size_t(DRAFT_TOP) * DRAFT_TOP, 4);
}

void Drafter::bind(MTL::ComputeCommandEncoder* e, const std::string& tensor, NS::UInteger index) const {
    e->setBuffer(weights_.buffer.get(), weights_[tensor].offset, index);
}

// Kernels that sum over a whole row use one threadgroup per row.
void Drafter::rows(MTL::ComputeCommandEncoder* e, uint32_t n) const {
    e->setThreadgroupMemoryLength(48, 0);
    e->dispatchThreadgroups(MTL::Size(n, 1, 1), MTL::Size(HIDDEN / 8, 1, 1));
}

void Drafter::product(MTL::ComputeCommandEncoder* e, uint32_t id, uint32_t rows, const NS::SharedPtr<MTL::Buffer>& x,
                      const NS::SharedPtr<MTL::Buffer>& y) const {
    dense_.encode(e, id, rows, x.get(), FROM_START, y.get(), 0);
    barrier(e);
}

void Drafter::encode_context(MTL::ComputeCommandEncoder* e, uint32_t n, uint32_t old, MTL::Buffer* taps) {
    dense_.encode(e, mix_, n, taps, FROM_START, mixed_.get(), 0);
    barrier(e);
    e->setComputePipelineState(context_norm_.get());
    e->setBuffer(mixed_.get(), 0, 0);
    bind(e, "hidden_norm.weight", 1);
    e->setBuffer(context_x_.get(), 0, 2);
    rows(e, n);
    barrier(e);
    for (const uint32_t i : {FULL, SLIDING}) {
        const DraftStore store{FIRST[i], COUNT[i], i == FULL ? 0 : old};
        const size_t skip = size_t(store.skip) * HIDDEN * 2, inputs[] = {skip, skip, skip};
        if (store.skip == n) break;
        dense_.encode(e, context_[i], n - store.skip, context_x_.get(), inputs, context_kv_[i].get(), 0);
        barrier(e);
        e->setComputePipelineState(context_store_.get());
        MTL::Buffer* const b[] = {context_kv_[i].get(), norms_.get(), k_.get(), v_.get(), pass_.get()};
        for (NS::UInteger j = 0; j < 5; j++) e->setBuffer(b[j], 0, j);
        e->setBytes(&store, sizeof store, 5);
        e->dispatchThreadgroups(MTL::Size(n - store.skip, size_t(store.count) * size_t(KV_HEADS), 1),
                                MTL::Size(32, 1, 1));
    }
    barrier(e);
}

void Drafter::convolve(MTL::ComputeCommandEncoder* e, const std::string& base) const {
    e->setComputePipelineState(conv_.get());
    e->setBuffer(x_.get(), 0, 0);
    e->setBuffer(taps_.get(), 0, 1);
    bind(e, base, 2);
    e->setBuffer(y_.get(), 0, 3);
    e->dispatchThreads(MTL::Size(HIDDEN / 4, DRAFT_BLOCK, 1), MTL::Size(64, 1, 1));
    barrier(e);
}

void Drafter::join(MTL::ComputeCommandEncoder* e, const std::string& base, const std::string& norm) const {
    e->setComputePipelineState(join_.get());
    e->setBuffer(y_.get(), 0, 0);
    e->setBuffer(taps_.get(), 0, 1);
    bind(e, base, 2);
    e->setBuffer(h_.get(), 0, 3);
    bind(e, norm, 4);
    e->setBuffer(x_.get(), 0, 5);
    rows(e, DRAFT_BLOCK);
    barrier(e);
}

void Drafter::encode_block(MTL::ComputeCommandEncoder* e) {
    e->setComputePipelineState(embed_.get());
    e->setBuffer(target_.buffer.get(), target_["model.llm.embed.weight"].offset, 0);
    e->setBuffer(target_.buffer.get(), target_["model.llm.embed_norm.weight"].offset, 1);
    bind(e, layer(0, "input_layernorm.weight"), 2);
    e->setBuffer(h_.get(), 0, 3);
    e->setBuffer(x_.get(), 0, 4);
    e->setBuffer(pass_.get(), 0, 5);
    rows(e, DRAFT_BLOCK);
    barrier(e);
    for (uint32_t i = 0; i < DRAFT_LAYERS; i++) {
        const Layer& l = layers_[i];
        const uint32_t seen = pass().position + DRAFT_BLOCK,
                       keys = i % 2 ? seen : std::min(seen, uint32_t(DRAFT_WINDOW)),
                       splits = std::clamp((keys + KEYS - 1) / KEYS, 1U, SPLITS);
        product(e, l.attention_taps, DRAFT_BLOCK, x_, taps_);
        convolve(e, layer(i, "attention_conv.base_kernel"));
        product(e, l.qkv, DRAFT_BLOCK, y_, products_);

        e->setComputePipelineState(qkv_.get());
        e->setBuffer(products_.get(), 0, 0);
        bind(e, layer(i, "self_attn.q_norm.weight"), 1);
        bind(e, layer(i, "self_attn.k_norm.weight"), 2);
        e->setBuffer(q_.get(), 0, 3);
        e->setBuffer(k_.get(), 0, 4);
        e->setBuffer(v_.get(), 0, 5);
        e->setBuffer(pass_.get(), 0, 6);
        e->setBytes(&i, 4, 7);
        e->dispatchThreadgroups(MTL::Size(DRAFT_BLOCK, size_t(DRAFT_HEADS) + size_t(KV_HEADS), 1), MTL::Size(32, 1, 1));
        barrier(e);
        e->setComputePipelineState(attend_.get());
        e->setBuffer(q_.get(), 0, 0);
        e->setBuffer(k_.get(), 0, 1);
        e->setBuffer(v_.get(), 0, 2);
        e->setBuffer(part_.get(), 0, 3);
        e->setBuffer(mass_.get(), 0, 4);
        e->setBuffer(pass_.get(), 0, 5);
        e->setBytes(&splits, 4, 6);
        e->setBytes(&i, 4, 7);
        e->dispatchThreadgroups(MTL::Size(KV_HEADS, splits, 1), MTL::Size(64, 1, 1));
        barrier(e);
        e->setComputePipelineState(heads_.get());
        e->setBuffer(part_.get(), 0, 0);
        e->setBuffer(mass_.get(), 0, 1);
        e->setBuffer(o_.get(), 0, 2);
        e->setBytes(&splits, 4, 3);
        e->dispatchThreads(MTL::Size(32, DRAFT_BLOCK * DRAFT_HEADS, 1), MTL::Size(32, 4, 1));
        barrier(e);
        product(e, l.out, DRAFT_BLOCK, o_, y_);
        join(e, layer(i, "attention_conv.base_kernel"), layer(i, "post_attention_layernorm.weight"));

        product(e, l.mlp_taps, DRAFT_BLOCK, x_, taps_);
        convolve(e, layer(i, "mlp_conv.base_kernel"));
        product(e, l.up, DRAFT_BLOCK, y_, wide_);
        e->setComputePipelineState(gate_.get());
        e->setBuffer(wide_.get(), 0, 0);
        e->setBuffer(o_.get(), 0, 1);
        e->dispatchThreads(MTL::Size(DRAFT_INNER / 4, DRAFT_BLOCK, 1), MTL::Size(64, 1, 1));
        barrier(e);
        product(e, l.down, DRAFT_BLOCK, o_, y_);
        join(e, layer(i, "mlp_conv.base_kernel"),
             i + 1 < DRAFT_LAYERS ? layer(i + 1, "input_layernorm.weight") : "norm.weight");
    }
}

void Drafter::encode_choice(MTL::ComputeCommandEncoder* e) {
    // The anchor's own row predicts nothing.
    const size_t skip = size_t(HIDDEN) * 2, inputs[] = {skip, skip, skip};
    dense_.encode(e, state_, DRAFT_DEPTH, x_.get(), inputs, z_.get(), 0);
    head_.encode(e, DRAFT_DEPTH, x_.get(), skip, {}, {token_.get(), raw_.get(), best_.get(), DRAFT_TOP});
    barrier(e);
    e->setComputePipelineState(scores_.get());
    e->setBuffer(token_.get(), 0, 0);
    e->setBuffer(raw_.get(), 0, 1);
    e->setBuffer(z_.get(), 0, 2);
    bind(e, "candidate_selector.predecessor_codebook", 3);
    bind(e, "candidate_selector.successor_codebook", 4);
    e->setBuffer(table_.get(), 0, 5);
    e->setBuffer(pass_.get(), 0, 6);
    e->dispatchThreads(MTL::Size(DRAFT_DEPTH * DRAFT_TOP * DRAFT_TOP, 1, 1), MTL::Size(64, 1, 1));
    barrier(e);
}
