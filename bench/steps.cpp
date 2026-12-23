// GPU time of one pass by row count, and how much of it goes away without each stage, at a given context length.
// usage: steps CHECKPOINT [CONTEXT]
#include "core.hpp"
#include "head.hpp"
#include "moe.hpp"
#include <algorithm>
#include <cstdio>
#include <stdexcept>

int main(int argc, char** argv) try {
    if (argc < 2) throw std::runtime_error("usage: steps CHECKPOINT [CONTEXT]");
    const uint32_t context = argc > 2 ? uint32_t(std::stoul(argv[2])) : 512;
    Gpu gpu;
    const Checkpoint weights(gpu, argv[1]);
    const Moe moe(gpu, weights, MAX_ROWS);
    bool experts = true;
    Core core(gpu, weights, context + 2 * MAX_ROWS,
              [&](MTL::ComputeCommandEncoder* e, uint32_t layer, uint32_t rows, MTL::Buffer* x, size_t xo,
                  MTL::Buffer* y, size_t yo) {
                  if (experts) moe.encode(e, layer, rows, x, xo, y, yo);
              });
    const Head output(gpu, weights);
    auto best = NS::TransferPtr(gpu.alloc(size_t(16) * 3 * Head::KEEP * 4));
    std::vector<uint32_t> token(MAX_ROWS);
    uint32_t next = 1;
    auto run = [&](uint32_t rows, bool head) {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        for (uint32_t i = 0; i < rows; i++) token[i] = (next = next * 48271U % 2147483647U) % 150000;
        core.chain(std::span(token).first(rows));
        auto* cb = gpu.queue->commandBuffer();
        auto* e = cb->computeCommandEncoder(MTL::DispatchTypeConcurrent);
        core.encode(e, rows);
        if (head) {
            e->memoryBarrier(MTL::BarrierScopeBuffers);
            output.encode(e, rows, core.output(), 0, {}, {best.get(), best.get(), best.get()});
        }
        e->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
        if (cb->error()) throw std::runtime_error(cb->error()->localizedDescription()->utf8String());
        return 1e3 * (cb->GPUEndTime() - cb->GPUStartTime());
    };
    while (core.length() < context) {
        run(MAX_ROWS, false);
        core.commit(MAX_ROWS);
    }
    auto median = [&](uint32_t rows, bool head) {
        std::vector<double> t;
        t.reserve(9);
        for (int i = 0; i < (rows > 16 ? 3 : 9); i++) t.push_back(run(rows, head && rows <= 16));
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
    };
    const std::pair<const char*, uint32_t> stages[] = {{"mix attn", Core::MIX_ATTENTION},
                                                       {"mix mlp", Core::MIX_MLP},
                                                       {"products", Core::PRODUCTS},
                                                       {"qkv", Core::QKV},
                                                       {"attend", Core::ATTEND}};
    printf("%5s %9s %9s | cost of: %9s", "rows", "pass ms", "+head", "experts");
    for (const auto& s : stages) printf(" %9s", s.first);
    printf("\n");
    for (const uint32_t rows : {1U, 4U, 8U, 16U, 512U, uint32_t(MAX_ROWS)}) {
        const double pass = median(rows, false);
        printf("%5u %9.2f %9.2f |", rows, pass, median(rows, true));
        experts = false;
        printf(" %18.2f", pass - median(rows, false));
        experts = true;
        for (const auto& s : stages) {
            core.skip = s.second;
            printf(" %9.2f", pass - median(rows, false));
        }
        core.skip = 0;
        printf("\n");
        fflush(stdout);
    }
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
