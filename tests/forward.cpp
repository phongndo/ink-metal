// Compares the engine's forward pass with the original weights, run by tools/research/reference.py (every row of one
// text) or tools/research/cut_accept.py (the answer rows of many, for tools/research/accept.py).
//
// The logits are a plain product with the BF16 unembedding. The engine's head takes its scores from the same rows, so
// an unembedding rounded to int8 would add an error here that the engine does not make.
#include "core.hpp"
#include "moe.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>

constexpr uint32_t VISITS = 48;

// The experts, straight from the definition (tests/moe_ref.metal).
class SlowExperts {
public:
    SlowExperts(Gpu& gpu, const Checkpoint& w) : w_(w) {
        const std::ifstream f("tests/moe_ref.metal");
        std::stringstream s;
        s << f.rdbuf();
        lib_ = NS::TransferPtr(gpu.compile(s.str()));
        route_ = NS::TransferPtr(gpu.pipeline(lib_.get(), "ref_route"));
        in_ = NS::TransferPtr(gpu.pipeline(lib_.get(), "ref_in"));
        out_ = NS::TransferPtr(gpu.pipeline(lib_.get(), "ref_out"));
        expert_ = NS::TransferPtr(gpu.alloc(size_t(MAX_ROWS) * 32));
        share_ = NS::TransferPtr(gpu.alloc(size_t(MAX_ROWS) * 32));
        inner_ = NS::TransferPtr(gpu.alloc(size_t(MAX_ROWS) * 8 * 1152 * 4));
    }
    void operator()(MTL::ComputeCommandEncoder* e, uint32_t layer, uint32_t rows, MTL::Buffer* x, size_t xo,
                    MTL::Buffer* y, size_t yo) const {
        const std::string p = "model.llm.layers." + std::to_string(layer) + ".mlp.";
        const uint32_t params[2] = {rows, layer >= 20};
        auto bind = [&](const std::string& n, NS::UInteger i) { e->setBuffer(w_.buffer.get(), w_[n].offset, i); };
        e->setComputePipelineState(route_.get());
        bind(p + "gate.weight", 0);
        bind(p + "gate.bias", 1);
        e->setBuffer(x, xo, 2);
        e->setBuffer(expert_.get(), 0, 3);
        e->setBuffer(share_.get(), 0, 4);
        e->setThreadgroupMemoryLength(512, 0);
        e->dispatchThreadgroups(MTL::Size(rows, 1, 1), MTL::Size(128, 1, 1));
        e->memoryBarrier(MTL::BarrierScopeBuffers);
        for (const bool second : {false, true}) {
            const std::string t = p + "experts." + (second ? "w2" : "w13") + "_weight";
            e->setComputePipelineState(second ? out_.get() : in_.get());
            bind(t, 0);
            bind(t + "_scale", 1);
            bind(params[1] ? t : t + "_amax", 2);
            bind(params[1] ? t : t + "_outer_scale_denominator", 3);
            e->setBuffer(expert_.get(), 0, 4);
            e->setBuffer(second ? share_.get() : x, second ? 0 : xo, 5);
            e->setBuffer(inner_.get(), 0, 6);
            e->setBytes(params, sizeof params, 7);
            if (second) e->setBuffer(y, yo, 8);
            e->dispatchThreads(second ? MTL::Size(2304, rows, 1) : MTL::Size(1152, size_t(rows) * 8, 1),
                               MTL::Size(32, 1, 1));
            e->memoryBarrier(MTL::BarrierScopeBuffers);
        }
    }

private:
    const Checkpoint& w_;
    NS::SharedPtr<MTL::Library> lib_;
    NS::SharedPtr<MTL::ComputePipelineState> route_, in_, out_;
    NS::SharedPtr<MTL::Buffer> expert_, share_, inner_;
};

// Little endian: u32 rows, prompt, k, traced; u32 token[rows]; u32 top[scored][k]; f32 logprob[scored][k];
// f32 state[48][traced][2304]. `scored` follows from the size of the file: the last rows, or all of them.
struct Reference {
    std::string name;
    uint32_t rows = 0, prompt = 0, k = 0, traced = 0, first = 0; // the first row that is scored
    std::vector<uint32_t> token, top;
    std::vector<float> logprob, state;
    explicit Reference(const std::filesystem::path& path) : name(path.stem().string()) {
        std::ifstream f(path, std::ios::binary);
        uint32_t head[4] = {};
        read(f, head, 4);
        rows = head[0];
        prompt = head[1];
        k = head[2];
        traced = head[3];
        token.resize(rows);
        state.resize(size_t(VISITS) * traced * HIDDEN);
        const size_t left = std::filesystem::file_size(path) - (4 + size_t(rows) + state.size()) * 4;
        const size_t scored = left / (size_t(k) * 8);
        if (scored > rows || scored + prompt <= rows || left % (size_t(k) * 8) || prompt == 0 || rows <= prompt)
            throw std::runtime_error("unexpected size of " + path.string());
        first = rows - uint32_t(scored);
        top.resize(scored * k);
        logprob.resize(top.size());
        read(f, token.data(), token.size());
        read(f, top.data(), top.size());
        read(f, logprob.data(), logprob.size());
        read(f, state.data(), state.size());
    }

private:
    template <class T> static void read(std::ifstream& f, T* to, size_t n) {
        if (!f.read(reinterpret_cast<char*>(to), std::streamsize(n * sizeof(T))))
            throw std::runtime_error("short reference file");
    }
};

// All logits before the soft cap, [LOGIT_ROWS, VALID_TOKENS].
constexpr uint32_t LOGIT_ROWS = 16; // of tests/head_ref.metal
class Logits {
public:
    Logits(Gpu& gpu, const Checkpoint& w) : gpu_(gpu), w_(w), out_(NS::TransferPtr(gpu.alloc(BYTES))) {
        const std::ifstream f("tests/head_ref.metal");
        std::stringstream s;
        s << f.rdbuf();
        lib_ = NS::TransferPtr(gpu.compile(s.str()));
        product_ = NS::TransferPtr(gpu.pipeline(lib_.get(), "head_reference"));
    }
    // Of LOGIT_ROWS rows of x, [.., HIDDEN] half, from `row` on.
    const float* operator()(MTL::Buffer* x, uint32_t row) const {
        const uint32_t tokens = VALID_TOKENS;
        gpu_.run([&](auto* e) {
            e->setComputePipelineState(product_.get());
            e->setBuffer(w_.buffer.get(), w_["model.llm.unembed.weight"].offset, 0);
            e->setBuffer(x, size_t(row) * HIDDEN * 2, 1);
            e->setBuffer(out_.get(), 0, 2);
            e->setBytes(&tokens, 4, 3);
            e->dispatchThreadgroups(MTL::Size(tokens, 1, 1), MTL::Size(32, 1, 1));
        });
        return static_cast<const float*>(out_->contents());
    }

private:
    static constexpr size_t BYTES = size_t(LOGIT_ROWS) * VALID_TOKENS * 4;
    const Gpu& gpu_;
    const Checkpoint& w_;
    NS::SharedPtr<MTL::Library> lib_;
    NS::SharedPtr<MTL::ComputePipelineState> product_;
    NS::SharedPtr<MTL::Buffer> out_;
};

struct Score {
    uint32_t rows = 0, agree = 0;
    double kl = 0, worst = 0;
    [[nodiscard]] double mean() const { return kl / std::max(rows, 1U); }
    // One row: its logits against the reference's largest log-probabilities.
    void add(const float* logit, const uint32_t* id, const float* logprob, uint32_t k) {
        double sum = 0, d = 0;
        for (uint32_t i = 0; i < VALID_TOKENS; i++) sum += double(std::exp(30 * std::tanh(logit[i] / 30)));
        for (uint32_t j = 0; j < k; j++) {
            const auto p = double(logprob[j]);
            d += std::exp(p) * (p - 30 * std::tanh(double(logit[id[j]]) / 30) + std::log(sum));
        }
        rows++;
        agree += std::max_element(logit, logit + VALID_TOKENS) - logit ==
                 id[std::max_element(logprob, logprob + k) - logprob];
        kl += d;
        worst = std::max(worst, d);
    }
};

// Pass sizes. As the engine does it: the prompt in large passes, then the answer in small ones. A long prompt starts
// with uneven passes, since state must carry across every boundary.
std::vector<uint32_t> passes(const Reference& ref) {
    std::vector<uint32_t> sizes = {24, 1, 2, 3, 5, 64, 1, 40, 17, 1, 1, 1, 1, 1, 9};
    const uint32_t uneven = std::accumulate(sizes.begin(), sizes.end(), 0U);
    if (ref.prompt <= uneven) sizes.clear();
    uint32_t left = ref.prompt - (sizes.empty() ? 0 : uneven);
    for (; left; left -= sizes.back()) sizes.push_back(std::min(left, uint32_t(MAX_ROWS)));
    for (left = ref.rows - ref.prompt; left; left -= sizes.back()) sizes.push_back(std::min(left, 8U));
    return sizes;
}

void print_states(const Reference& ref, const std::vector<float>& state) {
    // The median row: a row whose expert choice flipped is an outlier, a wrong formula is not.
    for (uint32_t v = 0; v < VISITS; v++) {
        std::vector<double> error;
        for (uint32_t r = 0; r < ref.traced; r++) {
            const size_t row = (size_t(v) * ref.traced + r) * HIDDEN;
            double err = 0, norm = 0;
            for (size_t i = row; i < row + HIDDEN; i++) {
                err += double(ref.state[i] - state[i]) * double(ref.state[i] - state[i]);
                norm += double(ref.state[i]) * double(ref.state[i]);
            }
            error.push_back(std::sqrt(err / norm));
        }
        std::sort(error.begin(), error.end());
        printf("%s%.4f", v % 12 ? " " : "\nmedian error entering visits: ", error[error.size() / 2]);
    }
    printf("\n");
}

int main(int argc, char** argv) try {
    std::vector<Reference> texts;
    int mode = 2;
    for (; mode < argc && std::string(argv[mode]) != "fast" && std::string(argv[mode]) != "slow"; mode++)
        texts.emplace_back(argv[mode]);
    if (texts.empty() || mode >= argc || argc > mode + 2)
        throw std::runtime_error("usage: forward CHECKPOINT REFERENCE... slow|fast [SCORES.tsv]");
    const bool fast = std::string(argv[mode]) == "fast";
    Gpu gpu;
    const Checkpoint weights(gpu, argv[1]);
    const SlowExperts experts(gpu, weights);
    const Moe moe(gpu, weights, MAX_ROWS);
    const Logits logits(gpu, weights);
    uint32_t longest = 0;
    for (const Reference& ref : texts) longest = std::max(longest, ref.rows);
    Core core(gpu, weights, longest,
              [&](MTL::ComputeCommandEncoder* e, uint32_t layer, uint32_t rows, MTL::Buffer* x, size_t xo,
                  MTL::Buffer* y, size_t yo) {
                  if (fast)
                      moe.encode(e, layer, rows, x, xo, y, yo);
                  else
                      experts(e, layer, rows, x, xo, y, yo);
              });
    auto trace = NS::TransferPtr(gpu.alloc(size_t(VISITS) * MAX_ROWS * HIDDEN * 4));
    const auto* traced = static_cast<const float*>(trace->contents());
    auto run = [&](const Reference& ref, uint32_t at, uint32_t n, bool states) { // stays uncommitted
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        core.chain(std::span(ref.token).subspan(at, n));
        auto* cb = gpu.queue->commandBuffer();
        auto* e = cb->computeCommandEncoder(MTL::DispatchTypeConcurrent);
        core.encode(e, n, states ? trace.get() : nullptr);
        e->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
        if (cb->error()) throw std::runtime_error(cb->error()->localizedDescription()->utf8String());
    };

    // The same pass must give the same bits every time; a difference means a race or uninitialised memory.
    bool good = true;
    std::vector<float> before;
    const uint32_t few = std::min(24U, texts[0].rows);
    for (int i = 0; i < 4; i++) {
        run(texts[0], 0, few, true);
        const size_t n = size_t(VISITS) * few * HIDDEN;
        good = good && (before.empty() || std::equal(before.begin(), before.end(), traced));
        before.assign(traced, traced + n);
    }
    printf("%s\n", good ? "repeats are bit-identical" : "REPEATS DIFFER");

    std::ofstream table;
    if (argc > mode + 1) {
        table.open(argv[mode + 1]);
        table << "text\trows\tkl\ttop1\tworst\n";
    }
    for (const Reference& ref : texts) {
        core.rewind(0);
        Score score[2]; // prompt, answer
        std::vector<float> state(ref.state.size());
        uint32_t at = 0;
        for (const uint32_t n : passes(ref)) {
            const uint32_t from = ref.rows - ref.traced; // rows with reference states
            run(ref, at, n, at + n > from);
            for (uint32_t r = std::max(at, from); r < at + n; r++)
                for (size_t v = 0; v < VISITS; v++)
                    std::copy_n(traced + (v * n + r - at) * HIDDEN, HIDDEN,
                                &state[(v * ref.traced + r - from) * HIDDEN]);
            for (uint32_t part = std::max(at, ref.first); part < at + n; part += LOGIT_ROWS) {
                const float* l = logits(core.output(), part - at);
                for (uint32_t r = part; r < std::min(part + LOGIT_ROWS, at + n); r++) {
                    const size_t entry = size_t(r - ref.first) * ref.k;
                    score[r + 1 >= ref.prompt].add(l + size_t(r - part) * VALID_TOKENS, &ref.top[entry],
                                                   &ref.logprob[entry], ref.k);
                }
            }
            core.commit(n);
            at += n;
        }
        const Score& answer = score[1];
        good = good && answer.mean() < 0.02;
        if (texts.size() > 1) printf("== %s\n", ref.name.c_str());
        if (ref.traced) print_states(ref, state);
        for (const Score& s : score)
            if (s.rows)
                printf("%s: %u positions, mean KL %.5f, top-1 agreement %.2f%%\n", &s == &answer ? "answer" : "prompt",
                       s.rows, s.mean(), 100.0 * s.agree / s.rows);
        printf("worst answer position: KL %.4f\n", answer.worst);
        fflush(stdout);
        if (table.is_open()) {
            table << ref.name << '\t' << answer.rows << '\t' << answer.mean() << '\t' << answer.agree << '\t'
                  << answer.worst << '\n';
            table.flush();
        }
    }
    if (table.is_open() && !table.good()) throw std::runtime_error(std::string("cannot write ") + argv[mode + 1]);
    return good ? 0 : 1;
} catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
