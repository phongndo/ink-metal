// The same tokens must give the same states however they are split into passes: alone, in chains whose last rows are
// rejected, or as branches of trees. Reports where the first difference appears. Nor may it matter whether the pass
// before had outputs, except for its first Core::SETTLE rows.
// usage: passes CHECKPOINT REFERENCE
#include "core.hpp"
#include "moe.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>

constexpr uint32_t VISITS = 48;

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("usage: passes CHECKPOINT REFERENCE");
    uint32_t head[4] = {};
    std::ifstream f(argv[2], std::ios::binary);
    f.read(reinterpret_cast<char*>(head), sizeof head);
    std::vector<uint32_t> token(std::min(head[0], 96U));
    f.read(reinterpret_cast<char*>(token.data()), std::streamsize(token.size() * 4));

    Gpu gpu;
    const Checkpoint weights(gpu, argv[1]);
    const Moe moe(gpu, weights, MAX_ROWS);
    Core core(gpu, weights, 4096,
              [&](MTL::ComputeCommandEncoder* e, uint32_t layer, uint32_t rows, MTL::Buffer* x, size_t xo,
                  MTL::Buffer* y, size_t yo) { moe.encode(e, layer, rows, x, xo, y, yo); });
    auto trace = NS::TransferPtr(gpu.alloc(size_t(VISITS) * SAVE_ROWS * HIDDEN * 4));
    auto run = [&](uint32_t rows, uint32_t unread = 0) {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto* cb = gpu.queue->commandBuffer();
        auto* e = cb->computeCommandEncoder(MTL::DispatchTypeConcurrent);
        core.encode(e, rows, 0, VISITS, rows > SAVE_ROWS ? nullptr : trace.get(), unread);
        e->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
        if (cb->error()) throw std::runtime_error(cb->error()->localizedDescription()->utf8String());
    };
    constexpr size_t STATE = size_t(VISITS) * HIDDEN;
    std::vector<float> plain(token.size() * STATE);
    auto keep = [&](uint32_t row, uint32_t rows, float* to) {
        const auto* from = static_cast<const float*>(trace->contents());
        for (size_t v = 0; v < VISITS; v++)
            memcpy(to + v * HIDDEN, from + (v * rows + row) * HIDDEN, size_t(HIDDEN) * 4);
    };
    for (size_t i = 0; i < token.size(); i++) {
        core.chain(std::span(token).subspan(i, 1));
        run(1);
        core.commit(1);
        keep(0, 1, plain.data() + i * STATE);
    }

    int bad = 0;
    std::vector<float> state(STATE);
    const char* const names[] = {"single rows again", "whole chains", "chains with rejected rows", "trees"};
    for (int kind = 0; kind < 4; kind++) {
        std::mt19937 random(7);
        core.rewind(0);
        uint32_t same = 0;
        double worst = 0;
        std::vector<double> errors[VISITS];
        uint32_t first_visit = VISITS, first_token = 0, first_rows = 0, first_row = 0;
        while (core.length() < token.size()) {
            const uint32_t at = core.length(), left = uint32_t(token.size()) - at;
            const uint32_t good = kind == 0 ? 1 : std::min(left, 1 + uint32_t(random() % 8));
            std::vector<uint32_t> pass, path;
            std::vector<int32_t> parent;
            for (uint32_t i = 0; i < good; i++) {
                // Rejected siblings come before and after the row that stays.
                if (kind == 3 && i && random() % 2) {
                    pass.push_back(uint32_t(random() % 100000));
                    parent.push_back(int32_t(path.back()));
                }
                parent.push_back(path.empty() ? -1 : int32_t(path.back()));
                path.push_back(uint32_t(pass.size()));
                pass.push_back(token[at + i]);
            }
            if (kind >= 2)
                for (uint32_t i = 0; i < 1 + random() % 4 && pass.size() < SAVE_ROWS; i++) {
                    parent.push_back(int32_t(pass.size()) - 1);
                    pass.push_back(uint32_t(random() % 100000));
                }
            const auto rows = uint32_t(pass.size());
            if (kind == 3)
                core.tree(pass, parent);
            else
                core.chain(pass);
            run(rows);
            for (uint32_t i = 0; i < good; i++) {
                keep(path[i], rows, state.data());
                const float* want = plain.data() + (at + i) * STATE;
                uint32_t v = 0;
                while (v < VISITS &&
                       std::equal(want + size_t(v) * HIDDEN, want + size_t(v + 1) * HIDDEN, &state[size_t(v) * HIDDEN]))
                    v++;
                same += v == VISITS;
                if (v < first_visit) {
                    first_visit = v;
                    first_token = at + i;
                    first_rows = rows;
                    first_row = path[i];
                }
                for (v = 0; v < VISITS; v++) {
                    double err = 0, norm = 0;
                    for (size_t c = 0; c < HIDDEN; c++) {
                        const double a = want[v * HIDDEN + c], b = state[v * HIDDEN + c];
                        err += (a - b) * (a - b);
                        norm += a * a;
                    }
                    errors[v].push_back(std::sqrt(err / norm));
                    worst = std::max(worst, errors[v].back());
                }
            }
            if (kind == 3)
                core.commit(path);
            else
                core.commit(good);
        }
        printf("%-26s %3u of %zu tokens bit-identical, worst relative error %.2g", names[kind], same, token.size(),
               worst);
        if (first_visit < VISITS)
            printf("; earliest at visit %u, token %u (row %u of %u)", first_visit, first_token, first_row, first_rows);
        printf("\n");
        if (worst > 0) {
            printf("  median and worst error entering visits:");
            for (const uint32_t v : {1U, 2U, 3U, 5U, 6U, 12U, 24U, 36U, 47U}) {
                std::sort(errors[v].begin(), errors[v].end());
                printf(" %u: %.1e %.1e", v, errors[v][errors[v].size() / 2], errors[v].back());
            }
            printf("\n");
        }
        bad += kind < 3 && same < token.size();
        // A tree pass sums over keys in another order. Rarely that flips a tied expert choice, which later visits
        // amplify, so only the median row counts, and only early on.
        for (const uint32_t v : {1U, 2U, 3U, 5U, 6U})
            if (worst > 0) bad += errors[v][errors[v].size() / 2] > 2e-3;
    }

    std::vector<uint16_t> output[2];
    for (const bool read : {true, false}) {
        core.rewind(0);
        for (uint32_t i = 0; i < SAVE_SLOTS / SAVE_ROWS; i++) { // other text in every place that keeps states
            core.chain(std::vector<uint32_t>(SAVE_ROWS, 1000 + i));
            run(SAVE_ROWS);
            core.commit(SAVE_ROWS);
        }
        core.rewind(0);
        for (const uint32_t at : {0U, uint32_t(SAVE_ROWS)}) {
            core.chain(std::span(token).subspan(at, SAVE_ROWS));
            run(SAVE_ROWS, at > 0 || read ? 0 : SAVE_ROWS);
            core.commit(SAVE_ROWS);
            if (at == 0) core.mark();
        }
        const auto* x = static_cast<const uint16_t*>(core.output()->contents());
        output[read].assign(x, x + size_t(SAVE_ROWS) * HIDDEN);
    }
    uint32_t differ = 0; // rows up to the last one that differs
    for (uint32_t i = 0; i < SAVE_ROWS * HIDDEN; i++)
        if (output[0][i] != output[1][i]) differ = i / HIDDEN + 1;
    const uint32_t early = core.rewind(SAVE_ROWS + Core::SETTLE - 1); // too close behind the pass without outputs
    printf("after a pass without outputs: the first %u rows differ, %u may; going back to %u rows after it gives %u\n",
           differ, Core::SETTLE, Core::SETTLE - 1, early);
    bad += differ != Core::SETTLE || early != 0;

    const auto many = uint32_t(token.size()), unread = many / 2 - 5; // part of a pass
    uint32_t first = 0;
    std::vector<uint16_t> whole;
    for (const uint32_t n : {0U, unread}) {
        core.rewind(0);
        core.chain(token);
        run(many, n);
        const auto* x = static_cast<const uint16_t*>(core.output()->contents());
        if (n == 0) whole.assign(x, x + size_t(many) * HIDDEN);
        for (uint32_t i = 0; n && i < many * HIDDEN; i++)
            if (whole[i] != x[i]) first = i / HIDDEN + 1;
        core.commit(many);
    }
    printf("with %u of %u rows unread: the first %u differ\n", unread, many, first);
    bad += first == 0 || first > unread + Core::SETTLE;
    return bad ? 1 : 0;
} catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
