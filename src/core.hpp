// The looped transformer: 24 layers, of which 6-17 run three times, as 48 layer visits over a pass of tokens.
#pragma once
#include "attend.hpp"
#include "dense.hpp"
#include "gpu.hpp"
#include "shaders/types.h"
#include <functional>
#include <map>
#include <span>
#include <vector>

// Routed experts: reads [rows, HIDDEN] half, writes [rows, HIDDEN] half.
using ExpertStage = std::function<void(MTL::ComputeCommandEncoder*, uint32_t layer, uint32_t rows, MTL::Buffer* x,
                                       size_t x_offset, MTL::Buffer* y, size_t y_offset)>;

class Core {
public:
    Core(Gpu& gpu, const Checkpoint& weights, uint32_t ctx, ExpertStage experts);
    // Describe the next pass: tokens that follow everything committed, one after another or as a tree of at most
    // SAVE_ROWS tokens. parent[i] < i is a row of the same pass, or -1 for the last committed token. The command buffer
    // that encode() wrote reads this when it runs, so it may be encoded earlier.
    void chain(std::span<const uint32_t> tokens) { plan(tokens, {}); }
    void tree(std::span<const uint32_t> tokens, std::span<const int32_t> parent) { plan(tokens, parent); }
    void encode(MTL::ComputeCommandEncoder* e, uint32_t rows, MTL::Buffer* trace = nullptr) {
        encode(e, rows, 0, VISITS, trace);
    }
    // Only visits first ..< stop, so that the GPU can start on the first ones while the others are being encoded.
    // Nothing will read output() of the first `unread` rows and the SETTLE rows after them, be it in the next pass: the
    // last visit leaves their experts out, or all but its keys and values if that is the whole pass. The last tap of
    // the first `unread` rows is what the output would be without that visit.
    void encode(MTL::ComputeCommandEncoder* e, uint32_t rows, uint32_t first, uint32_t stop,
                MTL::Buffer* trace = nullptr, uint32_t unread = 0);
    static constexpr uint32_t VISITS = 48;
    // Once the pass has run: its first `n` rows stay, or those of `path`, a branch from its root down.
    void commit(uint32_t n);
    void commit(std::span<const uint32_t> path);

    uint32_t length() const { return length_; } // tokens committed
    // Remembers the state at this length; rewind() returns to the longest remembered length up to `most` that can
    // still be continued from, and forgets the tokens after it. Row `most` of the text then has a valid output.
    void mark();
    uint32_t rewind(uint32_t most);

    MTL::Buffer* pass_buffer() const { return pass_.get(); } // the Pass
    // States for the drafter, [rows][4][HIDDEN] half.
    MTL::Buffer* taps() const { return taps_.get(); }
    // Final hidden states, [rows, HIDDEN] half.
    MTL::Buffer* output() const { return x_.get(); }

    // Benchmarks leave stages out to see what they cost; results are then meaningless.
    enum Stage : uint32_t { MIX_ATTENTION = 1, MIX_MLP = 2, PRODUCTS = 4, QKV = 8, ATTEND = 16 };
    uint32_t skip = 0;
    static constexpr uint32_t SETTLE = 6; // rows until no convolution of the last visit sees what was left out

private:
    struct Visit {
        uint32_t layer = 0, loop = 0, cap = 0;
        bool sliding = false;
        MTL::Buffer* kv = nullptr; // keys, then values
        size_t k = 0, v = 0;       // where they start
        NS::SharedPtr<MTL::Buffer> saved;
    };
    struct Layer {
        NS::SharedPtr<MTL::Buffer> rel, messages;
        uint32_t before = 0, after = 0;    // the products around attention
        uint32_t down[2] = {}, up[2] = {}; // the loop gates of attention and of the experts
        // Found once: looking up the 700 names of a pass would take an eighth of the time to encode it.
        const Tensor *query[2] = {}, *conv[2] = {}, *norm[2][3] = {}; // [mlp]
        const Tensor *q_clip = nullptr, *r_clip = nullptr, *k_conv = nullptr, *v_conv = nullptr;
    };
    struct Mark {
        uint32_t length = 0;
        bool read = true;           // whether that pass had outputs
        std::vector<uint8_t> saved; // the last three convolution inputs of every visit
    };
    Pass& pass() { return *static_cast<Pass*>(pass_->contents()); }
    void plan(std::span<const uint32_t> tokens, std::span<const int32_t> parent);
    void bind(MTL::ComputeCommandEncoder* e, const Tensor* tensor, NS::UInteger index) const;
    struct Mixer { // a variant of the mixing kernel, see core.metal
        bool mlp = false;
        uint32_t queries = 1;
        bool messages = false, restarts = false, arrives = false;
        uint32_t sources = 0;
    };
    void encode_start(MTL::ComputeCommandEncoder* e, uint32_t rows);
    static void by_row(MTL::ComputeCommandEncoder* e, uint32_t rows, uint32_t sums);
    void arrive(MTL::ComputeCommandEncoder* e, const Visit& from, bool mlp);
    void mix(MTL::ComputeCommandEncoder* e, const Visit& v, const Visit& before, bool mlp, uint32_t rows);
    void attention(MTL::ComputeCommandEncoder* e, const Visit& v, uint32_t rows, bool only_keys);
    MTL::ComputePipelineState* mixer(const Mixer& m);

    Gpu& gpu_;
    const Checkpoint& weights_;
    ExpertStage experts_;
    Dense dense_;
    Attend attend_;
    NS::SharedPtr<MTL::Library> library_;
    std::map<uint32_t, NS::SharedPtr<MTL::ComputePipelineState>> mixers_;
    NS::SharedPtr<MTL::ComputePipelineState> embed_, copy_, tap_, tap_output_, compact_, close_, blend_, qkv_[2];
    std::vector<Visit> visits_;
    std::vector<Layer> layers_;
    bool read_ = true;                  // whether the last pass had outputs
    uint32_t length_ = 0, written_ = 0; // tokens committed, and the most keys ever written (rings forget the oldest)
    uint32_t live_[3] = {0, 1, 2};      // slots of the last three tokens' convolution inputs, newest first
    uint32_t bank_ = 1;           // the next pass saves into slots bank_ * SAVE_ROWS and up, never where live_ points
    std::vector<uint32_t> moves_; // keys to move at the start of the next pass
    std::vector<Mark> marks_;
    NS::SharedPtr<MTL::Buffer> pass_, h_, start_, blocks_, x_, attn_, residual_, y_, gated_, sizes_, low_, gates_,
        products_, q_, r_, heads_, taps_, ring_, full_;
};
