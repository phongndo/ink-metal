// The output head against the definition, then its speed. Needs about 1.1 GB: of the model only the unembedding.
// usage: head CHECKPOINT [STATES]; STATES holds real output states, [n, 2304] half. Without it the test makes some.
#include "head.hpp"
#include "assets.hpp"
#include "noise.hpp"
#include "shaders/types.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
constexpr uint32_t ROWS = Head::ROWS, KEEP = Head::KEEP, AXES = 128;

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
std::string read_file(const char* path) {
    const std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("missing ") + path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}
template <class F> double run(const Gpu& gpu, F encode) {
    const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto* cb = gpu.queue->commandBuffer();
    auto* e = cb->computeCommandEncoder(MTL::DispatchTypeConcurrent);
    encode(e);
    e->endEncoding();
    cb->commit();
    cb->waitUntilCompleted();
    if (cb->error()) throw std::runtime_error(cb->error()->localizedDescription()->utf8String());
    return 1e3 * (cb->GPUEndTime() - cb->GPUStartTime());
}

// Truncated sampling as in State::choice of engine.cpp, over tokens in the order of their logits. `sum` is the mass of
// all tokens, relative to the first one.
struct Truncation {
    float temperature, top_p;
    uint32_t top_k;
};
constexpr Truncation TRUNCATIONS[] = {{1, 0.95F, 0}, {1, 0.99F, 0}, {0.6F, 0.95F, 0}, {1, 1, 50}};
constexpr size_t CUTS = std::size(TRUNCATIONS);
uint32_t truncated(const std::vector<uint32_t>& order, const std::vector<float>& logit, float sum, uint32_t position,
                   const Truncation& t) {
    auto score = [&](size_t i) { return 30 * std::tanh(logit[i] / 30) / t.temperature; };
    float mass = 0, best = -INFINITY;
    uint32_t token = order[0];
    for (size_t i = 0; i < order.size() && score(i) > score(0) - 20; i++) {
        if (i && (mass >= t.top_p * sum || (t.top_k && i == t.top_k))) break;
        if (const float v = score(i) + gumbel(7, position, order[i]); v > best) {
            best = v;
            token = order[i];
        }
        mass += std::exp(score(i) - score(0));
    }
    return token;
}

// States with the second moments of the basis (see tools/research/head_basis.py) that favour a few tokens each.
std::vector<__fp16> make_states(uint32_t n, const uint16_t* unembed, const std::string& basis) {
    constexpr uint32_t FLOATS = HIDDEN + 2 * AXES;
    if (basis.size() != size_t(FLOATS) * 4 + size_t(AXES) * HIDDEN) throw std::runtime_error("another basis");
    std::vector<float> f(FLOATS); // factors of the axes, energy along them, energy of the columns beyond them
    memcpy(f.data(), basis.data(), size_t(FLOATS) * 4);
    const auto* axis = reinterpret_cast<const int8_t*>(basis.data() + size_t(FLOATS) * 4);
    const float beyond = (1 - std::accumulate(f.begin() + AXES, f.begin() + 2 * AXES, 0.0F)) / float(HIDDEN);
    std::mt19937 random(1); // the same states every time
    std::normal_distribution<float> normal;
    std::vector<__fp16> out(size_t(n) * HIDDEN);
    std::vector<float> x(HIDDEN);
    for (uint32_t row = 0; row < n; row++) {
        for (uint32_t c = 0; c < HIDDEN; c++) x[c] = normal(random) * std::sqrt(beyond * f[2 * AXES + c]);
        for (uint32_t a = 0; a < AXES; a++) {
            const float along = normal(random) * std::sqrt(f[AXES + a]) * f[a];
            for (uint32_t c = 0; c < HIDDEN; c++) x[c] += along * axis[size_t(a) * HIDDEN + c];
        }
        for (float& v : x) v *= 200; // as long as real ones
        float logit = 45;
        for (int token = 0; token < 5; token++, logit *= 0.8F) {
            const uint16_t* w = unembed + size_t(random() % VALID_TOKENS) * HIDDEN;
            const float amount = logit * std::abs(normal(random));
            for (uint32_t c = 0; c < HIDDEN; c++) x[c] += amount * std::bit_cast<float>(uint32_t(w[c]) << 16);
        }
        for (uint32_t c = 0; c < HIDDEN; c++) out[size_t(row) * HIDDEN + c] = __fp16(x[c]);
    }
    return out;
}

struct Results {
    std::vector<uint32_t> token, chosen;
    std::vector<float> logit;
};
struct Buffers {
    explicit Buffers(Gpu& gpu)
        : token(NS::TransferPtr(gpu.alloc(size_t(ROWS) * KEEP * 4))),
          logit(NS::TransferPtr(gpu.alloc(size_t(ROWS) * KEEP * 4))),
          chosen(NS::TransferPtr(gpu.alloc(size_t(ROWS) * 4))) {}
    Results read(uint32_t rows) const {
        const auto* t = static_cast<const uint32_t*>(token->contents());
        const auto* c = static_cast<const uint32_t*>(chosen->contents());
        const auto* l = static_cast<const float*>(logit->contents());
        return {{t, t + size_t(rows) * KEEP}, {c, c + rows}, {l, l + size_t(rows) * KEEP}};
    }
    NS::SharedPtr<MTL::Buffer> token, logit, chosen;
};
} // namespace

int main(int argc, char** argv) try {
    if (argc < 2) throw std::runtime_error("usage: head CHECKPOINT [STATES]");
    Gpu gpu;
    Checkpoint weights(gpu, argv[1]);
    // Before the GPU reads anything, so that the rest of the model never enters memory.
    weights.settle(gpu, {"visual.", "llm.layers.", "llm.attn_res.", "llm.middle_cycle", "llm.embed", "llm.norm"});
    std::vector<__fp16> made;
    std::string file;
    if (argc > 2)
        file = read_file(argv[2]);
    else
        made = make_states(2048, static_cast<const uint16_t*>(weights.data("model.llm.unembed.weight")),
                           std::string(head_basis()));
    const size_t bytes = argc > 2 ? file.size() : made.size() * 2;
    const auto states = uint32_t(bytes / (size_t(HIDDEN) * 2)) / ROWS * ROWS;
    if (states == 0) throw std::runtime_error("needs at least 16 states");
    const auto x = NS::TransferPtr(gpu.alloc(size_t(states) * HIDDEN * 2));
    memcpy(x->contents(), argc > 2 ? static_cast<const void*>(file.data()) : made.data(), x->length());
    const auto position = NS::TransferPtr(gpu.alloc(size_t(states) * 4));
    std::iota(static_cast<uint32_t*>(position->contents()), static_cast<uint32_t*>(position->contents()) + states,
              100U);
    double t = now();
    const Head head(gpu, weights);
    printf("ready in %.2f s, reads %.1f MB, GPU memory %.2f GB\n", now() - t, double(head.code_bytes()) / 1e6,
           double(gpu.device->currentAllocatedSize()) / 1e9);
    const Buffers out(gpu);
    auto evaluate = [&](uint32_t first, uint32_t rows, float temperature) {
        run(gpu, [&](auto* e) {
            head.encode(e, rows, x.get(), size_t(first) * HIDDEN * 2,
                        {temperature, 7, position.get(), size_t(first) * 4},
                        {out.token.get(), out.logit.get(), out.chosen.get()});
        });
        return out.read(rows);
    };

    // A row's bits must not depend on the rows beside it.
    int bad = 0;
    for (const float temperature : {0.0F, 1.0F}) {
        const Results all = evaluate(0, ROWS, temperature);
        for (uint32_t rows = 1; rows < ROWS; rows++)
            for (uint32_t first = 0; first + rows <= ROWS; first += rows) {
                const Results some = evaluate(first, rows, temperature);
                bad += memcmp(some.token.data(), all.token.data() + size_t(first) * KEEP, some.token.size() * 4) != 0;
                bad += memcmp(some.logit.data(), all.logit.data() + size_t(first) * KEEP, some.logit.size() * 4) != 0;
                bad += memcmp(some.chosen.data(), all.chosen.data() + first, some.chosen.size() * 4) != 0;
            }
    }
    printf("passes of other sizes that differ: %d\n", bad);
    const Results all = evaluate(0, ROWS, 0);
    run(gpu, [&](auto* e) {
        head.encode(e, ROWS, x.get(), 0, {}, {out.token.get(), out.logit.get(), out.chosen.get(), DRAFT_TOP});
    });
    int wrong = 0;
    for (uint32_t r = 0; r < ROWS; r++)
        for (uint32_t k = 0; k < DRAFT_TOP; k++) {
            const size_t i = size_t(r) * DRAFT_TOP + k, j = size_t(r) * KEEP + k;
            wrong += static_cast<const uint32_t*>(out.token->contents())[i] != all.token[j];
            wrong += static_cast<const float*>(out.logit->contents())[i] != all.logit[j];
        }
    printf("entries of a short list that differ: %d\n", wrong);
    bad += wrong;

    const auto library = NS::TransferPtr(gpu.compile(read_file("tests/head_ref.metal")));
    const auto reference = NS::TransferPtr(gpu.pipeline(library.get(), "head_reference"));
    const auto exact = NS::TransferPtr(gpu.alloc(size_t(ROWS) * VALID_TOKENS * 4));
    struct Count {
        uint32_t top = 0, sampled[2] = {}, lost = 0, rows_lost = 0, fewest = KEEP, cut[CUTS] = {};
        double worst = 0, mass = 1, mean_mass = 0;
    };
    std::vector<Count> counts(ROWS);
    const uint32_t tokens = VALID_TOKENS;
    const float temperatures[] = {1.0F, 0.6F};
    for (uint32_t first = 0; first < states; first += ROWS) {
        run(gpu, [&](auto* e) {
            e->setComputePipelineState(reference.get());
            e->setBuffer(weights.buffer.get(), weights["model.llm.unembed.weight"].offset, 0);
            e->setBuffer(x.get(), size_t(first) * HIDDEN * 2, 1);
            e->setBuffer(exact.get(), 0, 2);
            e->setBytes(&tokens, 4, 3);
            e->dispatchThreadgroups(MTL::Size(VALID_TOKENS, 1, 1), MTL::Size(32, 1, 1));
        });
        const Results plain = evaluate(first, ROWS, 0),
                      sampled[] = {evaluate(first, ROWS, temperatures[0]), evaluate(first, ROWS, temperatures[1])};
        std::vector<std::thread> threads;
        threads.reserve(ROWS);
        for (uint32_t r = 0; r < ROWS; r++)
            threads.emplace_back([&, r] {
                Count& c = counts[r];
                const float* l = static_cast<const float*>(exact->contents()) + size_t(r) * VALID_TOKENS;
                std::vector<uint32_t> order(VALID_TOKENS);
                std::iota(order.begin(), order.end(), 0U);
                std::partial_sort(order.begin(), order.begin() + DRAFT_TOP, order.end(),
                                  [&](uint32_t a, uint32_t b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
                const uint32_t* token = plain.token.data() + size_t(r) * KEEP;
                const float* logit = plain.logit.data() + size_t(r) * KEEP;
                c.top += plain.chosen[r] != order[0];
                uint32_t lost = 0, kept = 0;
                for (uint32_t k = 0; k < DRAFT_TOP; k++)
                    lost += std::find(token, token + KEEP, order[k]) == token + KEEP;
                c.lost += lost;
                c.rows_lost += lost > 0;
                double mass = 0, total = 0;
                for (; kept < KEEP && token[kept] != ~0U; kept++) {
                    c.worst = std::max(c.worst, double(std::abs(logit[kept] - l[token[kept]])));
                    mass += std::exp(30 * std::tanh(double(l[token[kept]]) / 30) - 30);
                }
                c.fewest = std::min(c.fewest, kept);
                float most[2] = {-INFINITY, -INFINITY};
                uint32_t best[2] = {};
                for (uint32_t v = 0; v < VALID_TOKENS; v++) {
                    const float score = 30 * std::tanh(l[v] / 30), noise = gumbel(7, first + r + 101, v);
                    total += std::exp(double(score) - 30);
                    for (int k = 0; k < 2; k++)
                        if (const float s = score / temperatures[k] + noise; s > most[k]) {
                            most[k] = s;
                            best[k] = v;
                        }
                }
                for (int k = 0; k < 2; k++) c.sampled[k] += sampled[k].chosen[r] != best[k];
                c.mass = std::min(c.mass, mass / total);
                c.mean_mass += mass / total;
                std::vector<uint32_t> sorted(VALID_TOKENS);
                std::iota(sorted.begin(), sorted.end(), 0U);
                std::partial_sort(sorted.begin(), sorted.begin() + 4096, sorted.end(),
                                  [&](uint32_t a, uint32_t b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
                sorted.resize(4096); // more than any of these truncations keeps, but for the flattest rows
                std::vector<float> value(sorted.size());
                for (size_t i = 0; i < sorted.size(); i++) value[i] = l[sorted[i]];
                const std::vector<uint32_t> some(token, token + kept);
                const std::vector<float> some_value(logit, logit + kept);
                for (size_t k = 0; k < CUTS; k++) {
                    const Truncation& cut = TRUNCATIONS[k];
                    auto part = [&](float v, float top) {
                        return std::exp(30 * (std::tanh(v / 30) - std::tanh(top / 30)) / cut.temperature);
                    };
                    double everything = 0, known = 0;
                    for (uint32_t v = 0; v < VALID_TOKENS; v++) everything += part(l[v], value[0]);
                    for (const float v : some_value) known += part(v, some_value[0]);
                    const uint32_t at = first + r + 101;
                    c.cut[k] += truncated(sorted, value, float(everything), at, cut) !=
                                truncated(some, some_value, float(known), at, cut);
                }
            });
        for (auto& thread : threads) thread.join();
    }
    Count sum;
    for (const Count& c : counts) {
        sum.top += c.top;
        for (int k = 0; k < 2; k++) sum.sampled[k] += c.sampled[k];
        for (size_t k = 0; k < CUTS; k++) sum.cut[k] += c.cut[k];
        sum.lost += c.lost;
        sum.rows_lost += c.rows_lost;
        sum.fewest = std::min(sum.fewest, c.fewest);
        sum.worst = std::max(sum.worst, c.worst);
        sum.mass = std::min(sum.mass, c.mass);
        sum.mean_mass += c.mean_mass;
    }
    printf("%u states: wrong first token %u, wrong sample %u (T=1) %u (T=0.6), of the top 16 lost %u in %u rows\n",
           states, sum.top, sum.sampled[0], sum.sampled[1], sum.lost, sum.rows_lost);
    // Only real states are as peaked as truncation expects.
    for (size_t k = 0; k < CUTS && argc > 2; k++)
        printf("T=%g top_p=%g top_k=%u: %u tokens differ from truncating all logits\n", TRUNCATIONS[k].temperature,
               TRUNCATIONS[k].top_p, TRUNCATIONS[k].top_k, sum.cut[k]);
    printf("largest error of a logit %.5f, fewest candidates %u, probability kept at T=1: mean %.5f, least %.3f\n",
           sum.worst, sum.fewest, sum.mean_mass / states, sum.mass);

    constexpr int REPEATS = 8, SAMPLES = 25;
    auto time = [&](auto encode) {
        std::this_thread::sleep_for(std::chrono::milliseconds(700)); // keeps the chip cool
        std::vector<double> ms;
        ms.reserve(SAMPLES);
        for (int i = 0; i < SAMPLES; i++)
            ms.push_back(run(gpu,
                             [&](auto* e) {
                                 for (int k = 0; k < REPEATS; k++) {
                                     encode(e);
                                     e->memoryBarrier(MTL::BarrierScopeBuffers);
                                 }
                             }) /
                         REPEATS);
        std::sort(ms.begin(), ms.end());
        return ms[SAMPLES / 2];
    };
    for (const uint32_t rows : {1U, 7U, 16U}) {
        double ms[2];
        for (int noisy = 0; noisy < 2; noisy++)
            ms[noisy] = time([&](auto* e) {
                head.encode(e, rows, x.get(), 0, {float(noisy), 7, position.get(), 0},
                            {out.token.get(), out.logit.get(), out.chosen.get()});
            });
        printf("%2u rows: %.3f ms of GPU time, %.3f with noise\n", rows, ms[0], ms[1]);
    }
    // Real states lost no first token in 15,776 of the target, one in 8,272 of the drafter, and 2% of the top 16. Those
    // made here are flatter and lose 6%.
    const uint32_t most = states * DRAFT_TOP / (argc > 2 ? 30 : 12);
    const bool good = bad == 0 && sum.worst < 0.001 && sum.fewest > KEEP / 2 && sum.top <= states / 1000 &&
                      sum.sampled[0] <= states / 1000 && sum.lost <= most;
    printf("%s\n", good ? "ok" : "FAILED");
    return good ? 0 : 1;
} catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
