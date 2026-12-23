#include "core.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace {
constexpr uint32_t LAYERS = 24, CORE_START = 6, CORE_END = 18, LOOPS = 3, BLOCK_LAYERS = 6, NONE = ~0U;
// Block buffers: completed blocks 0, 1 and 3 have one each. Block 2 and the final sum of a loop pass become the next
// pass's messages while that pass writes its own, so they alternate between two.
enum Slot : uint32_t { B0, B1, B2, B2_ALT, B3, LAST, LAST_ALT, SLOTS };

uint32_t block2(uint32_t loop) {
    return loop % 2 ? B2_ALT : B2;
}
uint32_t last(uint32_t loop) {
    return loop % 2 ? LAST_ALT : LAST;
}

std::string name(uint32_t layer, const char* tensor) {
    return "model.llm.layers." + std::to_string(layer) + "." + tensor;
}

void barrier(MTL::ComputeCommandEncoder* e) {
    e->memoryBarrier(MTL::BarrierScopeBuffers);
}
} // namespace

Core::Core(Gpu& gpu, const Checkpoint& weights, uint32_t ctx, ExpertStage experts)
    : gpu_(gpu), weights_(weights), experts_(std::move(experts)), dense_(gpu, weights), attend_(gpu) {
    library_ = NS::TransferPtr(gpu.library("core"));
    auto make = [&](const char* n) { return NS::TransferPtr(gpu.pipeline(library_.get(), n)); };
    copy_ = make("copy");
    tap_ = make("tap");
    tap_output_ = make("tap_output");
    compact_ = make("compact");
    embed_ = make("embed");
    close_ = make("close_loop");
    blend_ = make("blend");
    for (const bool dynamic : {false, true}) {
        auto c = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
        c->setConstantValue(&dynamic, MTL::DataTypeBool, 4);
        qkv_[dynamic] = NS::TransferPtr(gpu.pipeline(library_.get(), "qkv", c.get()));
    }
    auto buffer = [&](size_t width, size_t element) { return NS::TransferPtr(gpu.alloc(MAX_ROWS * width * element)); };
    pass_ = NS::TransferPtr(gpu.alloc(sizeof(Pass)));
    h_ = buffer(HIDDEN, 2);
    start_ = buffer(HIDDEN, 2);
    blocks_ = buffer(size_t(HIDDEN) * SLOTS, 2);
    x_ = buffer(size_t(HIDDEN) * 3, 2);
    attn_ = buffer(HIDDEN, 2);
    residual_ = buffer(HIDDEN, 2);
    y_ = buffer(HIDDEN, 2);
    gated_ = buffer(size_t(HIDDEN) * 6, 2);
    sizes_ = buffer(3, 8);
    low_ = buffer(size_t(LOOP_RANK) * 3, 2);
    gates_ = buffer(size_t(HIDDEN) * 6, 2);
    products_ = buffer(P_DV + 32, 2);
    q_ = buffer(QKV_DIM, 2);
    r_ = buffer(HEADS * REL_DIM, 2);
    heads_ = buffer(QKV_DIM, 2);
    taps_ = buffer(size_t(HIDDEN) * DRAFT_TAPS, 2);

    for (uint32_t i = 0; i < LAYERS; i++) {
        Layer l;
        l.rel = NS::TransferPtr(gpu.alloc(size_t(REL_EXTENT) * REL_DIM * 2));
        const auto* from = static_cast<const __bf16*>(weights.data(name(i, "attn.rel_logits_proj.proj")));
        auto* to = static_cast<__fp16*>(l.rel->contents());
        for (uint32_t d = 0; d < REL_EXTENT; d++)
            for (uint32_t j = 0; j < REL_DIM; j++) {
                uint32_t bits = uint32_t(reinterpret_cast<const uint16_t*>(from)[j * REL_EXTENT + d]) << 16;
                float value = 0;
                memcpy(&value, &bits, 4);
                to[d * REL_DIM + j] = __fp16(value);
            }
        if (i >= CORE_START && i < CORE_END) {
            const char* const inputs[] = {"attn", "k", "v", "mlp"};
            for (uint32_t mlp = 0; mlp < 2; mlp++) {
                std::vector<Dense::Part> down, up;
                for (uint32_t m = 0; m < (mlp ? 1U : 3U); m++) {
                    const std::string gate = name(i, "controllers.") + inputs[mlp ? 3 : m];
                    down.push_back({gate + ".down_weight", m});
                    up.push_back({gate + ".gain_weight", m});
                    up.push_back({gate + ".forget_weight", m});
                }
                l.down[mlp] = dense_.add(down);
                l.up[mlp] = dense_.add(up);
            }
            l.messages = NS::TransferPtr(gpu.alloc(size_t(HIDDEN) * 16));
            auto* out = static_cast<float*>(l.messages->contents());
            const auto* q = static_cast<const float*>(weights.data("model.llm.middle_cycle_cross_pass_queries"));
            const auto* kv = static_cast<const float*>(weights.data("model.llm.middle_cycle_cross_pass_kv_queries"));
            const size_t row = size_t(i - CORE_START) * 2 * HIDDEN;
            memcpy(out, q + row, HIDDEN * 4);
            memcpy(out + HIDDEN, kv + row, HIDDEN * 4);
            memcpy(out + size_t(HIDDEN) * 2, kv + row + HIDDEN, HIDDEN * 4);
            memcpy(out + size_t(HIDDEN) * 3, q + row + HIDDEN, HIDDEN * 4);
        }
        std::vector<Dense::Part> parts = {
            {name(i, "attn.wq_du.weight"), 0},     {name(i, "attn.wr_du.weight"), 0},
            {name(i, "attn.wk_dv.weight"), 1},     {name(i, "attn.wv_dv.weight"), 2},
            {name(i, "attn.gate_attn.weight"), 0}, {name(i, "attn.attn_sink_proj.weight"), 0}};
        if (i % BLOCK_LAYERS == BLOCK_LAYERS - 1) {
            parts.push_back({name(i, "attn.k_sconv.weight_proj"), 1});
            parts.push_back({name(i, "attn.v_sconv.weight_proj"), 2});
        }
        l.before = dense_.add(parts);
        const uint32_t at[] = {P_Q, P_R, P_K, P_V, P_GATE, P_SINK, P_DK, P_DV};
        for (size_t part = 0; part < parts.size(); part++)
            if (dense_.offset(l.before, part) != at[part]) throw std::runtime_error("unexpected product layout");
        l.after = dense_.add({{name(i, "attn.wo_ud.weight"), 0}});
        const bool sliding = i % BLOCK_LAYERS != BLOCK_LAYERS - 1;
        const auto find = [&](const char* tensor) { return &weights[name(i, tensor)]; };
        const auto query = [&](const char* kind, uint32_t layer) {
            return &weights["model.llm.attn_res." + std::string(kind) + "_queries." + std::to_string(layer)];
        };
        l.query[0] = query("attn", i ? i - 1 : 0); // layer 0 has a single source, so any query gives the same mixture
        l.query[1] = query("mlp", i);
        l.conv[0] = find("attn_sconv.weight");
        l.conv[1] = find("mlp_sconv.weight");
        l.norm[0][0] = find(sliding ? "attn_norm.weight" : "q_input_norm.weight");
        l.norm[0][1] = find(sliding ? "attn_norm.weight" : "k_input_norm.weight");
        l.norm[0][2] = find(sliding ? "attn_norm.weight" : "v_input_norm.weight");
        l.norm[1][0] = find("mlp_norm.weight");
        l.q_clip = find("attn.q_l2_clip.scale");
        l.r_clip = find("attn.rel_l2_clip.scale");
        l.k_conv = find(sliding ? "attn.k_sconv.weight" : "attn.k_sconv.static_w");
        l.v_conv = find(sliding ? "attn.v_sconv.weight" : "attn.v_sconv.static_w");
        layers_.push_back(std::move(l));
    }
    // Keys and values of all sliding visits share one buffer, those of the full visits another.
    constexpr size_t FULL = VISITS / BLOCK_LAYERS;
    const uint32_t caps[] = {(ctx + MAX_ROWS + 31) / 32 * 32, uint32_t(WINDOW_RING)};
    ring_ = NS::TransferPtr(gpu.alloc((VISITS - FULL) * 2 * caps[1] * KV_DIM * 2));
    full_ = NS::TransferPtr(gpu.alloc(FULL * 2 * caps[0] * KV_DIM * 2));
    size_t used[2] = {};
    auto visit = [&](uint32_t layer, uint32_t loop) {
        Visit v;
        v.layer = layer;
        v.loop = loop;
        v.sliding = layer % BLOCK_LAYERS != BLOCK_LAYERS - 1;
        v.cap = caps[v.sliding];
        v.kv = v.sliding ? ring_.get() : full_.get();
        const size_t bytes = size_t(v.cap) * KV_DIM * 2;
        v.k = used[v.sliding];
        v.v = v.k + bytes;
        used[v.sliding] += 2 * bytes;
        v.saved = NS::TransferPtr(gpu.alloc(size_t(SAVE_SLOTS) * SAVE_WIDTH * 2));
        visits_.push_back(std::move(v));
    };
    for (uint32_t i = 0; i < CORE_START; i++) visit(i, 0);
    for (uint32_t loop = 0; loop < LOOPS; loop++)
        for (uint32_t i = CORE_START; i < CORE_END; i++) visit(i, loop);
    for (uint32_t i = CORE_END; i < LAYERS; i++) visit(i, 0);
}

void Core::bind(MTL::ComputeCommandEncoder* e, const Tensor* tensor, NS::UInteger index) const {
    e->setBuffer(weights_.buffer.get(), tensor->offset, index);
}

void Core::plan(std::span<const uint32_t> tokens, std::span<const int32_t> parent) {
    const bool tree = !parent.empty(), small = tokens.size() <= SAVE_ROWS;
    if (tokens.empty() || tokens.size() > MAX_ROWS || (tree && (parent.size() != tokens.size() || !small)))
        throw std::runtime_error("Core: bad pass");
    Pass& p = pass();
    p.rows = uint32_t(tokens.size());
    p.base = length_;
    p.tree = tree;
    p.moves = uint32_t(moves_.size());
    p.move_to = length_ - p.moves;
    std::copy(moves_.begin(), moves_.end(), p.move_from);
    moves_.clear();
    for (uint32_t r = 0; r < p.rows; r++) {
        const int32_t up = tree ? parent[r] : int32_t(r) - 1;
        if (up >= int32_t(r)) throw std::runtime_error("Core: a row must follow its parent");
        p.token[r] = tokens[r];
        p.pos[r] = up < 0 ? length_ : p.pos[up] + 1;
        // Ancestors: rows of this pass, then the live slots.
        int32_t at = up;
        uint32_t older = 0;
        for (int32_t& previous : p.prev[r]) {
            previous = at >= 0 ? at : ~int32_t(live_[older++]);
            if (at >= 0) at = tree ? parent[size_t(at)] : at - 1;
        }
        if (small) {
            p.sees[r] = 1U << r | (up < 0 ? 0 : p.sees[up]);
            p.save[r] = int32_t(bank_ * SAVE_ROWS + r);
        } else {
            p.save[r] = p.rows - r <= 3 ? int32_t(bank_ * SAVE_ROWS + p.rows - 1 - r) : -1;
        }
    }
    written_ = std::max(written_, length_ + p.rows);
}

void Core::commit(uint32_t n) {
    const Pass& p = pass();
    if (n == 0 || n > p.rows || (p.rows > SAVE_ROWS && n != p.rows)) throw std::runtime_error("Core: bad commit");
    if (n <= SAVE_ROWS) {
        uint32_t path[SAVE_ROWS];
        for (uint32_t i = 0; i < n; i++) path[i] = i;
        commit(std::span<const uint32_t>(path, n));
        return;
    }
    for (uint32_t i = 0; i < 3; i++) live_[i] = uint32_t(p.save[n - 1 - i]);
    length_ += n;
    bank_ = (bank_ + 1) % (SAVE_SLOTS / SAVE_ROWS);
}

void Core::commit(std::span<const uint32_t> path) {
    const Pass& p = pass();
    uint32_t next[3];
    const auto n = uint32_t(path.size());
    for (uint32_t i = 0; i < 3; i++) next[i] = i < n ? uint32_t(p.save[path[n - 1 - i]]) : live_[i - n];
    std::copy(next, next + 3, live_);
    // Rows that already sit in their place, usually all of them, need no move.
    uint32_t still = 0;
    while (still < n && path[still] == still) still++;
    for (uint32_t i = still; i < n; i++) moves_.push_back(length_ + path[i]);
    length_ += n;
    bank_ = (bank_ + 1) % (SAVE_SLOTS / SAVE_ROWS);
}

void Core::mark() {
    constexpr size_t SLOT = SAVE_WIDTH * 2, MOST = 16;
    if (!moves_.empty()) throw std::runtime_error("Core: mark() needs a pass without a tree before it");
    std::erase_if(marks_, [&](const Mark& m) { return m.length >= length_; });
    if (marks_.size() == MOST) marks_.erase(marks_.begin());
    Mark m{length_, read_, std::vector<uint8_t>(visits_.size() * 3 * SLOT)};
    uint8_t* to = m.saved.data();
    for (const Visit& v : visits_)
        for (const uint32_t slot : live_) {
            memcpy(to, static_cast<const uint8_t*>(v.saved->contents()) + slot * SLOT, SLOT);
            to += SLOT;
        }
    marks_.push_back(std::move(m));
}

uint32_t Core::rewind(uint32_t most) {
    if (most >= length_ + (read_ ? 0 : SETTLE)) return length_;
    moves_.clear();
    // The ring must still hold the whole window before the new end.
    const uint32_t reach = WINDOW_RING - REL_EXTENT;
    const auto ahead = [&](const Mark& m) { return m.length + (m.read ? 0 : SETTLE) > most; };
    while (!marks_.empty() && (ahead(marks_.back()) || marks_.back().length + reach < written_)) {
        if (!ahead(marks_.back()))
            marks_.clear(); // older ones are out of reach too
        else
            marks_.pop_back();
    }
    constexpr size_t SLOT = SAVE_WIDTH * 2;
    length_ = marks_.empty() ? 0 : marks_.back().length;
    read_ = marks_.empty() || marks_.back().read;
    if (length_ == 0) written_ = 0;
    for (uint32_t i = 0; i < 3; i++) live_[i] = i;
    bank_ = 1;
    const uint8_t* from = marks_.empty() ? nullptr : marks_.back().saved.data();
    for (const Visit& v : visits_) {
        if (from)
            memcpy(v.saved->contents(), from, 3 * SLOT);
        else
            memset(v.saved->contents(), 0, 3 * SLOT);
        if (from) from += 3 * SLOT;
    }
    return length_;
}

MTL::ComputePipelineState* Core::mixer(const Mixer& m) {
    auto& p = mixers_[uint32_t(m.mlp) | uint32_t(m.queries == 3) << 1 | uint32_t(m.messages) << 2 |
                      uint32_t(m.restarts) << 3 | uint32_t(m.arrives) << 4 | m.sources << 5];
    if (!p) {
        auto c = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
        c->setConstantValue(&m.mlp, MTL::DataTypeBool, NS::UInteger(0));
        c->setConstantValue(&m.queries, MTL::DataTypeUInt, 1);
        c->setConstantValue(&m.messages, MTL::DataTypeBool, 2);
        c->setConstantValue(&m.restarts, MTL::DataTypeBool, 3);
        c->setConstantValue(&m.sources, MTL::DataTypeUInt, 5);
        c->setConstantValue(&m.arrives, MTL::DataTypeBool, 6);
        p = NS::TransferPtr(gpu_.pipeline(library_.get(), "mix", c.get()));
    }
    return p.get();
}

// One threadgroup per row, which adds up `sums` vectors.
void Core::by_row(MTL::ComputeCommandEncoder* e, uint32_t rows, uint32_t sums) {
    constexpr uint32_t THREADS = HIDDEN / 4, GROUPS = THREADS / 32;
    e->setThreadgroupMemoryLength(size_t(GROUPS) * sums * 16, 0);
    e->dispatchThreadgroups(MTL::Size(rows, 1, 1), MTL::Size(THREADS, 1, 1));
}

// The output of the stage before `v`'s attention or experts, and where it joins the partial sum.
void Core::arrive(MTL::ComputeCommandEncoder* e, const Visit& from, bool mlp) {
    e->setBuffer((mlp ? h_ : residual_).get(), 0, 0);
    e->setBuffer(pass_.get(), 0, 10);
    e->setBuffer((mlp ? attn_ : y_).get(), 0, 11);
    bind(e, layers_[from.layer].conv[!mlp], 12);
    e->setBuffer(from.saved.get(), 0, 13);
}

void Core::mix(MTL::ComputeCommandEncoder* e, const Visit& v, const Visit& before, bool mlp, uint32_t rows) {
    if (skip & (mlp ? MIX_MLP : MIX_ATTENTION)) return;
    const uint32_t block = v.layer / BLOCK_LAYERS;
    const bool boundary = v.layer % BLOCK_LAYERS == 0, messages = v.loop > 0;
    const bool enters = v.layer == CORE_START; // the state entering the loop is kept for its three passes
    const Mixer m{mlp,
                  !mlp && !v.sliding ? 3U : 1U,
                  messages,
                  mlp && boundary,
                  mlp || (&before != &v && !(enters && v.loop)),
                  mlp || !boundary ? block + 1 : block};
    MixP p{{B0, B1, block2(v.layer >= CORE_END ? LOOPS - 1 : v.loop), B3},
           NONE,
           {block2(v.loop + 1), last(v.loop + 1)},
           uint32_t(mlp ? SAVE_ATTN : SAVE_MLP)};
    if (!mlp && boundary) p.store = p.block[block];
    e->setComputePipelineState(mixer(m));
    if (m.arrives)
        arrive(e, mlp ? v : before, mlp);
    else
        e->setBuffer((enters ? start_ : h_).get(), 0, 0);
    e->setBuffer(blocks_.get(), 0, 1);
    bind(e, layers_[v.layer].query[mlp], 2);
    auto norms = [&] {
        for (uint32_t i = 0; i < (mlp ? 1U : 3U); i++) bind(e, layers_[v.layer].norm[mlp][i], 3 + i);
    };
    norms();
    e->setBuffer(gated_.get(), 0, 6);
    if (messages) e->setBuffer(layers_[v.layer].messages.get(), 0, 7);
    e->setBuffer(x_.get(), 0, 8);
    e->setBytes(&p, sizeof p, 9);
    e->setBuffer(pass_.get(), 0, 10);
    e->setBuffer((mlp ? residual_ : enters ? start_ : h_).get(), 0, 14);
    e->setBuffer(sizes_.get(), 0, 15);
    by_row(e, rows, 10);
    if (!messages) return;

    // Gates through a rank-64 bottleneck.
    const Layer& l = layers_[v.layer];
    const size_t input = size_t(MAX_ROWS) * HIDDEN * 2 * 2, inputs[] = {0, input, 2 * input};
    const size_t lows[] = {0, LOOP_RANK * 2, LOOP_RANK * 4};
    barrier(e);
    dense_.encode(e, l.down[mlp], rows, gated_.get(), inputs, low_.get(), 0);
    barrier(e);
    dense_.encode(e, l.up[mlp], rows, low_.get(), lows, gates_.get(), 0, dense_.width(l.down[mlp]));
    barrier(e);
    const uint32_t lanes = mlp ? 1 : 3;
    e->setComputePipelineState(blend_.get());
    e->setBuffer(gated_.get(), 0, 0);
    e->setBuffer(sizes_.get(), 0, 1);
    e->setBuffer(gates_.get(), 0, 2);
    norms();
    e->setBuffer(x_.get(), 0, 6);
    e->setBytes(&lanes, 4, 7);
    by_row(e, rows, 1);
}

void Core::attention(MTL::ComputeCommandEncoder* e, const Visit& v, uint32_t rows, bool only_keys) {
    const uint32_t i = v.layer;
    const size_t width = size_t(MAX_ROWS) * HIDDEN * 2;
    const bool own = !v.sliding || v.loop > 0; // k and v have inputs of their own
    const size_t inputs[] = {0, own ? width : 0, own ? 2 * width : 0};
    if (!(skip & PRODUCTS)) dense_.encode(e, layers_[i].before, rows, x_.get(), inputs, products_.get(), 0);
    barrier(e);

    const AttnP p{v.cap, v.sliding ? uint32_t(REL_EXTENT) : 0, 0, dense_.width(layers_[i].before)};
    e->setComputePipelineState(qkv_[!v.sliding].get());
    e->setBuffer(products_.get(), 0, 0);
    bind(e, layers_[i].q_clip, 6);
    bind(e, layers_[i].r_clip, 7);
    bind(e, layers_[i].k_conv, 8);
    bind(e, layers_[i].v_conv, 9);
    e->setBuffer(q_.get(), 0, 10);
    e->setBuffer(r_.get(), 0, 11);
    e->setBuffer(v.kv, v.k, 12);
    e->setBuffer(v.kv, v.v, 13);
    e->setBuffer(v.saved.get(), 0, 14);
    e->setBuffer(pass_.get(), 0, 15);
    e->setBytes(&p, sizeof p, 16);
    if (!(skip & QKV)) e->dispatchThreadgroups(MTL::Size(rows, KV_HEADS, 1), MTL::Size(32, 1, 1));
    barrier(e);
    if (only_keys) return;

    if (!(skip & ATTEND))
        attend_.encode(
            e, {q_.get(), r_.get(), v.kv, v.k, v.v, layers_[i].rel.get(), pass_.get(), products_.get(), heads_.get()},
            rows, p.cap, p.window, p.width);
    barrier(e);
    const size_t from_start[] = {0, 0, 0};
    if (!(skip & PRODUCTS)) dense_.encode(e, layers_[i].after, rows, heads_.get(), from_start, attn_.get(), 0);
    barrier(e);
}

// Moves the keys of the last tree together and embeds the tokens.
void Core::encode_start(MTL::ComputeCommandEncoder* e, uint32_t rows) {
    if (rows <= SAVE_ROWS) {
        e->setComputePipelineState(compact_.get());
        e->setBuffer(pass_.get(), 0, 1);
        for (const bool sliding : {false, true}) {
            const Visit& any = visits_[sliding ? 0 : BLOCK_LAYERS - 1];
            const AttnP p{any.cap, sliding, 0, 0};
            MTL::Buffer* const kv = any.kv;
            e->setBuffer(kv, 0, 0);
            e->setBytes(&p, sizeof p, 2);
            e->dispatchThreads(MTL::Size(32, kv->length() / (size_t(any.cap) * HEAD_DIM * 2), 1), MTL::Size(32, 4, 1));
        }
    }
    e->setComputePipelineState(embed_.get());
    bind(e, &weights_["model.llm.embed.weight"], 0);
    bind(e, &weights_["model.llm.embed_norm.weight"], 1);
    e->setBuffer(h_.get(), 0, 2);
    e->setBuffer(pass_.get(), 0, 3);
    by_row(e, rows, 1);
    barrier(e);
}

void Core::encode(MTL::ComputeCommandEncoder* e, uint32_t rows, uint32_t first, uint32_t stop, MTL::Buffer* trace,
                  uint32_t unread) {
    const bool read = unread < rows;
    if (stop == VISITS) read_ = read;
    if (first == 0) encode_start(e, rows);
    constexpr uint32_t TAPS[] = {5, 23, 41}; // visits whose input the drafter reads, besides the output
    auto tap = [&](MTL::ComputePipelineState* p, MTL::Buffer* from, uint32_t which, uint32_t begin, uint32_t end) {
        const size_t skip = size_t(begin) * HIDDEN * 2;
        e->setComputePipelineState(p);
        e->setBuffer(from, skip, 0);
        e->setBuffer(taps_.get(), skip * DRAFT_TAPS, 1);
        e->setBytes(&which, 4, 2);
        e->dispatchThreads(MTL::Size(HIDDEN / 4, end - begin, 1), MTL::Size(64, 1, 1));
    };
    // The model's output from the state after the visit before `arrives`, or from the partial sum.
    auto finish = [&](const Visit* arrives, uint32_t n, MTL::Buffer* to) {
        const MixP p{{B0, B1, block2(LOOPS - 1), B3}, NONE, {0, 0}, SAVE_MLP};
        e->setComputePipelineState(mixer({false, 1, false, false, arrives != nullptr, 4}));
        if (arrives)
            arrive(e, *arrives, false);
        else
            e->setBuffer(h_.get(), 0, 0);
        e->setBuffer(blocks_.get(), 0, 1);
        bind(e, &weights_["model.llm.attn_res.output_query"], 2);
        for (NS::UInteger i = 3; i < 6; i++) bind(e, &weights_["model.llm.norm.weight"], i);
        e->setBuffer(to, 0, 8);
        e->setBytes(&p, sizeof p, 9);
        e->setBuffer(h_.get(), 0, 14);
        by_row(e, n, 10);
        barrier(e);
    };
    // The visit whose output arrives; there is none for the first.
    const Visit* before = &visits_[first ? first - 1 : 0];
    for (uint32_t at = first; at < stop; at++) {
        const Visit& v = visits_[at];
        const bool enters = v.layer == CORE_START;
        if (enters && v.loop > 0) {
            e->setComputePipelineState(close_.get());
            arrive(e, *before, false);
            e->setBuffer(blocks_.get(), size_t(last(v.loop - 1)) * MAX_ROWS * HIDDEN * 2, 1);
            by_row(e, rows, 1);
            barrier(e);
        }
        mix(e, v, *before, false, rows);
        barrier(e);
        // Both read the partial sum that entered the visit.
        if (trace) {
            e->setComputePipelineState(copy_.get());
            e->setBuffer((enters ? start_ : h_).get(), 0, 0);
            e->setBuffer(trace, size_t(at) * rows * HIDDEN * 4, 1);
            e->dispatchThreads(MTL::Size(size_t(rows) * HIDDEN / 4, 1, 1), MTL::Size(256, 1, 1));
        }
        for (uint32_t i = 0; i < 3; i++)
            if (at == TAPS[i]) tap(tap_.get(), h_.get(), i, 0, rows);
        if (at + 1 == VISITS && unread) {
            finish(nullptr, unread, attn_.get());
            tap(tap_output_.get(), attn_.get(), 3, 0, unread);
        }
        const bool only_keys = !read && at + 1 == VISITS;
        attention(e, v, rows, only_keys);
        if (only_keys) return;
        mix(e, v, *before, true, rows);
        barrier(e);
        // The next pass needs the last three rows.
        const uint32_t from = at + 1 == VISITS && rows > 3 ? std::min(unread, rows - 3) / 16 * 16 : 0;
        const size_t start = size_t(from) * HIDDEN * 2;
        experts_(e, v.layer, rows - from, x_.get(), start, y_.get(), start);
        barrier(e);
        before = &v;
    }
    if (stop < VISITS) return;
    finish(before, rows, x_.get());
    tap(tap_output_.get(), x_.get(), 3, unread, rows);
}
